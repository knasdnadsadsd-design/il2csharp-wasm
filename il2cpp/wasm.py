"""Small, bounds-checked reader for the WebAssembly binary format.

This module deliberately stops at decoded module structure. WebAssembly
function indices are not native VAs, and must not be fed to the x64/ARM64
lifters or the PE/ELF registration scanners.
"""

from il2cpp.prelude import *  # noqa: F401,F403
import gzip


class WasmFormatError(ValueError):
    pass


def _uleb(data, pos, end=None):
    limit = len(data) if end is None else min(end, len(data))
    value = shift = 0
    while pos < limit and shift < 70:
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7f) << shift
        if byte < 0x80:
            return value, pos
        shift += 7
    raise WasmFormatError('truncated or oversized unsigned LEB128')


def _sleb(data, pos, bits=32, end=None):
    limit = len(data) if end is None else min(end, len(data))
    value = shift = 0
    while pos < limit and shift < bits + 7:
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7f) << shift
        shift += 7
        if byte < 0x80:
            if byte & 0x40:
                value -= 1 << shift
            if value < -(1 << (bits - 1)) or value >= (1 << (bits - 1)):
                raise WasmFormatError('signed LEB128 value out of range')
            return value, pos
    raise WasmFormatError('truncated or oversized signed LEB128')


def _name(data, pos, end):
    size, pos = _uleb(data, pos, end)
    stop = pos + size
    if stop > end:
        raise WasmFormatError('name extends past section')
    try:
        value = data[pos:stop].decode('utf-8')
    except UnicodeDecodeError as ex:
        raise WasmFormatError('invalid UTF-8 name') from ex
    return value, stop


class WasmFunction:
    __slots__ = ('index', 'type_index', 'body_offset', 'body_end', 'locals')

    def __init__(self, index, type_index, body_offset, body_end, locals_):
        self.index = index
        self.type_index = type_index
        self.body_offset = body_offset
        self.body_end = body_end
        self.locals = locals_


class WasmCodeGenModule:
    __slots__ = ('name', 'address', 'method_pointer_count', 'method_pointers')

    def __init__(self, name, address, method_pointer_count, method_pointers):
        self.name = name
        self.address = address
        self.method_pointer_count = method_pointer_count
        self.method_pointers = method_pointers


class WasmModule:
    """Parsed WASM sections, function index space, and active table data."""

    def __init__(self, data):
        if data[:8] != b'\x00asm\x01\x00\x00\x00':
            raise WasmFormatError('not a WebAssembly 1.0 module')
        self.data = data
        self.reloc_applied = 0
        self.sections = {}
        self.types = []
        self.imports = []
        self.function_types = []
        self.functions = {}
        self.exports = {}
        self.table_min = 0
        self.table_max = None
        self.table_functions = []
        self.memory_min_pages = 0
        self.memory_imported = False
        self.global_initial_values = []
        self.global_types = []
        self._imported_global_count = 0
        self.data_segments = []
        self._linear_memory = None
        self._read_sections()
        self._read_types()
        self._read_imports()
        self._read_memories()
        self._read_globals()
        self._read_tables()
        self._read_function_section()
        self._read_exports()
        self._read_elements()
        self._read_code()
        self._read_data()
        self.is_wasm = True
        self.is64 = False
        self.image_base = 0
        self.d = self.memory_image()

    @staticmethod
    def _vector(data, pos, end, read_item):
        count, pos = _uleb(data, pos, end)
        values = []
        for _ in range(count):
            item, pos = read_item(pos, end)
            values.append(item)
        if pos != end:
            raise WasmFormatError('trailing bytes in vector section')
        return values

    def _read_sections(self):
        pos = 8
        previous = 0
        while pos < len(self.data):
            section_id = self.data[pos]
            pos += 1
            size, pos = _uleb(self.data, pos)
            stop = pos + size
            if stop > len(self.data):
                raise WasmFormatError('section extends past end of module')
            if section_id > 12:
                raise WasmFormatError('unknown section id %d' % section_id)
            if section_id:
                if section_id in self.sections or section_id < previous:
                    raise WasmFormatError('duplicate or out-of-order section')
                previous = section_id
                self.sections[section_id] = (pos, stop)
            pos = stop

    def _section(self, section_id):
        return self.sections.get(section_id, (0, 0))

    def _read_types(self):
        start, end = self._section(1)
        if not end:
            return
        count, pos = _uleb(self.data, start, end)
        for _ in range(count):
            if pos >= end or self.data[pos] != 0x60:
                raise WasmFormatError('unsupported function type form')
            pos += 1
            n, pos = _uleb(self.data, pos, end)
            params = tuple(self.data[pos:pos + n])
            pos += n
            nr, pos = _uleb(self.data, pos, end)
            results = tuple(self.data[pos:pos + nr])
            pos += nr
            if pos > end:
                raise WasmFormatError('truncated function type')
            self.types.append((params, results))
        if pos != end:
            raise WasmFormatError('trailing bytes in type section')

    def _read_imports(self):
        start, end = self._section(2)
        if not end:
            return
        count, pos = _uleb(self.data, start, end)
        for _ in range(count):
            module, pos = _name(self.data, pos, end)
            name, pos = _name(self.data, pos, end)
            if pos >= end:
                raise WasmFormatError('truncated import descriptor')
            kind = self.data[pos]
            pos += 1
            if kind == 0:
                type_index, pos = _uleb(self.data, pos, end)
                item = (module, name, kind, type_index)
            elif kind == 1:
                elem_type = self.data[pos]
                pos += 1
                limits, pos = self._limits(pos, end)
                item = (module, name, kind, (elem_type, limits))
                if self.table_min == 0:
                    self.table_min = limits[0]
                    self.table_max = limits[1]
            elif kind == 2:
                limits, pos = self._limits(pos, end)
                if self.memory_imported:
                    raise WasmFormatError('multiple imported memories are not supported')
                self.memory_imported = True
                self.memory_min_pages = limits[0]
                item = (module, name, kind, limits)
            elif kind == 3:
                if pos + 2 > end:
                    raise WasmFormatError('truncated global import')
                item = (module, name, kind, (self.data[pos], self.data[pos + 1]))
                self._imported_global_count += 1
                self.global_initial_values.append(None)
                self.global_types.append((self.data[pos], self.data[pos + 1]))
                pos += 2
            else:
                raise WasmFormatError('unknown import kind %d' % kind)
            self.imports.append(item)
        if pos != end:
            raise WasmFormatError('trailing bytes in import section')

    def _read_memories(self):
        start, end = self._section(5)
        if not end:
            return
        count, pos = _uleb(self.data, start, end)
        if count > 1 or (count and self.memory_imported):
            raise WasmFormatError('multiple or mixed memories are not supported')
        for _ in range(count):
            limits, pos = self._limits(pos, end)
            self.memory_min_pages = limits[0]
        if pos != end:
            raise WasmFormatError('trailing bytes in memory section')

    def _read_globals(self):
        start, end = self._section(6)
        if not end:
            return
        count, pos = _uleb(self.data, start, end)
        for _ in range(count):
            if pos + 2 > end:
                raise WasmFormatError('truncated global type')
            value_type = self.data[pos]
            mutability = self.data[pos + 1]
            self.global_types.append((value_type, mutability))
            pos += 2
            value = None
            if pos >= end:
                raise WasmFormatError('truncated global initializer')
            opcode = self.data[pos]
            pos += 1
            if opcode == 0x41:
                value, pos = _sleb(self.data, pos, 32, end)
            elif opcode == 0x42:
                value, pos = _sleb(self.data, pos, 64, end)
            elif opcode == 0x43:
                if pos + 4 > end:
                    raise WasmFormatError('truncated f32 global initializer')
                value = struct.unpack_from('<f', self.data, pos)[0]
                pos += 4
            elif opcode == 0x44:
                if pos + 8 > end:
                    raise WasmFormatError('truncated f64 global initializer')
                value = struct.unpack_from('<d', self.data, pos)[0]
                pos += 8
            elif opcode == 0x23:
                _, pos = _uleb(self.data, pos, end)
            elif opcode not in (0xd0,):
                raise WasmFormatError('unsupported global initializer opcode 0x%02x' % opcode)
            if pos >= end or self.data[pos] != 0x0b:
                raise WasmFormatError('unterminated global initializer')
            pos += 1
            self.global_initial_values.append(value)
        if pos != end:
            raise WasmFormatError('trailing bytes in global section')

    def _read_tables(self):
        start, end = self._section(4)
        if not end:
            return
        count, pos = _uleb(self.data, start, end)
        if count > 1:
            raise WasmFormatError('multiple tables are not supported yet')
        for _ in range(count):
            if pos >= end:
                raise WasmFormatError('truncated table type')
            elem_type = self.data[pos]
            pos += 1
            limits, pos = self._limits(pos, end)
            if self.table_min and self.table_min != limits[0]:
                raise WasmFormatError('incompatible imported and defined table sizes')
            self.table_min, self.table_max = limits
            self.table_element_type = elem_type
        if pos != end:
            raise WasmFormatError('trailing bytes in table section')

    def _limits(self, pos, end):
        flags, pos = _uleb(self.data, pos, end)
        minimum, pos = _uleb(self.data, pos, end)
        maximum = None
        if flags & 1:
            maximum, pos = _uleb(self.data, pos, end)
        return (minimum, maximum), pos

    def _read_function_section(self):
        start, end = self._section(3)
        if not end:
            return
        count, pos = _uleb(self.data, start, end)
        self.function_types = []
        for _ in range(count):
            index, pos = _uleb(self.data, pos, end)
            if index >= len(self.types):
                raise WasmFormatError('function references missing type')
            self.function_types.append(index)
        if pos != end:
            raise WasmFormatError('trailing bytes in function section')

    def _read_exports(self):
        start, end = self._section(7)
        if not end:
            return
        count, pos = _uleb(self.data, start, end)
        for _ in range(count):
            name, pos = _name(self.data, pos, end)
            kind = self.data[pos]
            pos += 1
            index, pos = _uleb(self.data, pos, end)
            self.exports[name] = (kind, index)
        if pos != end:
            raise WasmFormatError('trailing bytes in export section')

    def _const_i32(self, pos, end):
        if pos >= end or self.data[pos] != 0x41:
            raise WasmFormatError('expected i32.const offset expression')
        value, pos = _sleb(self.data, pos + 1, 32, end)
        if pos >= end or self.data[pos] != 0x0b:
            raise WasmFormatError('unterminated offset expression')
        return value, pos + 1

    def _read_elements(self):
        start, end = self._section(9)
        if not end:
            return
        count, pos = _uleb(self.data, start, end)
        for _ in range(count):
            flags, pos = _uleb(self.data, pos, end)
            if flags == 0:
                offset, pos = self._const_i32(pos, end)
                table_index = 0
                expressions = False
            elif flags == 2:
                table_index, pos = _uleb(self.data, pos, end)
                offset, pos = self._const_i32(pos, end)
                expressions = False
                if pos >= end or self.data[pos] != 0:
                    raise WasmFormatError('unsupported element kind')
                pos += 1
            elif flags in (4, 6):
                if flags == 6:
                    table_index, pos = _uleb(self.data, pos, end)
                    offset, pos = self._const_i32(pos, end)
                else:
                    table_index = 0
                    offset, pos = self._const_i32(pos, end)
                expressions = True
            else:
                raise WasmFormatError('unsupported element segment flags %d' % flags)
            count_items, pos = _uleb(self.data, pos, end)
            items = []
            for _ in range(count_items):
                if expressions:
                    if pos >= end or self.data[pos] != 0xd2:
                        raise WasmFormatError('unsupported element expression')
                    value, pos = _uleb(self.data, pos + 1, end)
                    if pos >= end or self.data[pos] != 0x0b:
                        raise WasmFormatError('unterminated element expression')
                    pos += 1
                else:
                    value, pos = _uleb(self.data, pos, end)
                items.append(value)
            if table_index == 0:
                if offset < 0:
                    raise WasmFormatError('negative table element offset')
                required = offset + len(items)
                if required > 10000000:
                    raise WasmFormatError('implausibly large function table')
                if len(self.table_functions) < required:
                    self.table_functions.extend([None] * (required - len(self.table_functions)))
                self.table_functions[offset:required] = items
        if pos != end:
            raise WasmFormatError('trailing bytes in element section')
        if self.table_functions:
            self.table_min = max(self.table_min, len(self.table_functions))

    def _read_code(self):
        start, end = self._section(10)
        if not end:
            if self.function_types:
                raise WasmFormatError('function section has no code section')
            return
        count, pos = _uleb(self.data, start, end)
        if count != len(self.function_types):
            raise WasmFormatError('function and code counts differ')
        imported_functions = sum(1 for item in self.imports if item[2] == 0)
        for local_index, type_index in enumerate(self.function_types):
            body_size, pos = _uleb(self.data, pos, end)
            body_end = pos + body_size
            if body_end > end:
                raise WasmFormatError('function body extends past code section')
            nlocals, cursor = _uleb(self.data, pos, body_end)
            locals_ = []
            for _ in range(nlocals):
                count_local, cursor = _uleb(self.data, cursor, body_end)
                if cursor >= body_end:
                    raise WasmFormatError('truncated local declaration')
                valtype = self.data[cursor]
                cursor += 1
                if count_local > 10000000:
                    raise WasmFormatError('implausibly large local vector')
                locals_.extend([valtype] * count_local)
            if cursor >= body_end or self.data[body_end - 1] != 0x0b:
                raise WasmFormatError('function body has no end opcode')
            index = imported_functions + local_index
            self.functions[index] = WasmFunction(index, type_index, cursor,
                                                  body_end, tuple(locals_))
            pos = body_end
        if pos != end:
            raise WasmFormatError('trailing bytes in code section')

    def _read_data(self):
        start, end = self._section(11)
        if not end:
            return
        count, pos = _uleb(self.data, start, end)
        for _ in range(count):
            flags, pos = _uleb(self.data, pos, end)
            if flags == 0:
                memory_index = 0
                offset, pos = self._const_i32(pos, end)
            elif flags == 2:
                memory_index, pos = _uleb(self.data, pos, end)
                offset, pos = self._const_i32(pos, end)
            elif flags == 1:
                memory_index, offset = None, None
            else:
                raise WasmFormatError('unsupported data segment flags %d' % flags)
            size, pos = _uleb(self.data, pos, end)
            stop = pos + size
            if stop > end:
                raise WasmFormatError('data segment extends past section')
            self.data_segments.append((memory_index, offset, pos, size))
            pos = stop
        if pos != end:
            raise WasmFormatError('trailing bytes in data section')

    def function_body(self, index):
        function = self.functions.get(index)
        if function is None:
            return None
        return self.data[function.body_offset:function.body_end]

    def va2off(self, va):
        return va if isinstance(va, int) and 0 <= va < len(self.d) else None

    def valid_va(self, va):
        return self.va2off(va) is not None

    def qword(self, va):
        off = self.va2off(va)
        return struct.unpack_from('<I', self.d, off)[0] if off is not None and off + 4 <= len(self.d) else None

    def dword(self, va):
        return self.qword(va)

    def read(self, va, size):
        off = self.va2off(va)
        return self.d[off:off + size] if off is not None else None

    def read_qword_array(self, va, count):
        off = self.va2off(va)
        if off is None or count < 0 or off + count * 4 > len(self.d):
            return []
        return list(struct.unpack_from('<%dI' % count, self.d, off)) if count else []

    def cstr(self, va, maxlen=256):
        off = self.va2off(va)
        if off is None:
            return None
        stop = self.d.find(b'\x00', off, min(len(self.d), off + maxlen))
        if stop < 0:
            return None
        try:
            return self.d[off:stop].decode('utf-8')
        except UnicodeDecodeError:
            return None

    def is_exec_va(self, va):
        return va in self.functions

    def table_function(self, element_index):
        if 0 <= element_index < len(self.table_functions):
            return self.table_functions[element_index]
        return None

    def memory_image(self, max_size=512 * 1024 * 1024):
        """Materialize active data segments into a bounded linear-memory image."""
        if self._linear_memory is not None:
            if len(self._linear_memory) > max_size:
                raise WasmFormatError('initialized memory exceeds safety limit')
            return self._linear_memory
        spans = []
        end = 0
        for memory_index, offset, data_pos, size in self.data_segments:
            if memory_index is None:
                continue
            if memory_index != 0 or offset is None or offset < 0:
                raise WasmFormatError('unsupported active data segment')
            stop = offset + size
            if stop > max_size:
                raise WasmFormatError('initialized memory exceeds safety limit')
            spans.append((offset, stop, data_pos))
            end = max(end, stop)
        # Active data segments cover initialized bytes, not the module's full
        # zero-filled linear memory. Unity's IL2CPP stack pointer and BSS cells
        # often sit above the final data segment, so derive a bounded extent
        # from the declared initial pages and constant global addresses too.
        extent = max(end, self.memory_min_pages * 65536)
        for value in self.global_initial_values:
            if isinstance(value, int) and value >= 0:
                extent = max(extent, value + 1)
        if extent > max_size:
            raise WasmFormatError('initial linear memory exceeds safety limit')
        if extent:
            extent = (extent + 65535) & ~65535
        result = bytearray(extent)
        for start, stop, data_pos in spans:
            result[start:stop] = self.data[data_pos:data_pos + stop - start]
        self._linear_memory = bytes(result)
        return self._linear_memory

    def codegen_modules(self, image_names):
        """Recover Unity IL2CPP module tables from 32-bit WASM memory.

        In the Unity WebGL layout, each module begins with its UTF-8 name,
        method-pointer count, and a pointer to an array of WebAssembly table
        indices. Metadata method row IDs are one-based indices into that
        array. Names and array contents are validated before being accepted.
        """
        memory = self.memory_image()
        modules = {}
        for name in image_names:
            encoded = name.encode('utf-8') + b'\x00'
            name_at = memory.find(encoded)
            if name_at < 0:
                continue
            name_ptr = struct.pack('<I', name_at)
            refs = []
            pos = 0
            while True:
                pos = memory.find(name_ptr, pos)
                if pos < 0:
                    break
                if pos & 3 == 0:
                    refs.append(pos)
                pos += 1
            if len(refs) != 1:
                continue
            address = refs[0]
            if address + 12 > len(memory):
                continue
            count, pointers = struct.unpack_from('<II', memory, address + 4)
            if count > 2000000 or (count and pointers + count * 4 > len(memory)):
                continue
            values = struct.unpack_from('<%dI' % count, memory, pointers) if count else ()
            nonzero = [value for value in values if value]
            if nonzero and sum(1 for value in nonzero
                               if self.table_function(value) is not None) < len(nonzero) * 0.98:
                continue
            modules[name] = WasmCodeGenModule(name, address, count, pointers)
        return modules

    def method_function(self, module, method_rid):
        """Map a one-based MethodDef RID to its defined WebAssembly function."""
        if not module or method_rid <= 0 or method_rid > module.method_pointer_count:
            return None
        offset = module.method_pointers + (method_rid - 1) * 4
        memory = self.memory_image()
        if offset + 4 > len(memory):
            return None
        table_index = struct.unpack_from('<I', memory, offset)[0]
        function_index = self.table_function(table_index)
        return function_index if function_index in self.functions else None


    def resolve_metadata_methods(self, metadata):
        """Return (modules, method-index -> WASM function-index) for metadata."""
        modules = self.codegen_modules(image.name for image in metadata.images)
        resolved = {}
        for image in metadata.images:
            module = modules.get(image.name)
            if module is None:
                continue
            type_end = min(image.type_start + image.type_count,
                           len(metadata.typedefs))
            for td in metadata.typedefs[image.type_start:type_end]:
                method_end = min(td.method_start + td.method_count,
                                 len(metadata.methods))
                for method in metadata.methods[td.method_start:method_end]:
                    function_index = self.method_function(module, method.rid)
                    if function_index is not None:
                        resolved[method.index] = function_index
        return modules, resolved

    def metadata_registration(self, metadata):
        """Read the classic 32-bit IL2CPP metadata registration from WASM memory."""
        memory = self.memory_image()
        type_count = len(metadata.typedefs)
        anchor = None
        field_offsets = 0
        type_sizes = 0
        for pos in range(0, len(memory) - 16, 4):
            if struct.unpack_from('<I', memory, pos)[0] != type_count or \
                    struct.unpack_from('<I', memory, pos + 8)[0] != type_count:
                continue
            fo = struct.unpack_from('<I', memory, pos + 4)[0]
            sz = struct.unpack_from('<I', memory, pos + 12)[0]
            if fo + 16 > len(memory) or sz + 16 > len(memory):
                continue
            valid = 0
            for index in (1, 2, 3):
                entry = struct.unpack_from('<I', memory, fo + index * 4)[0]
                if entry and entry + 4 <= len(memory) and \
                        struct.unpack_from('<I', memory, entry)[0] < 0x10000:
                    valid += 1
            if valid >= 2:
                anchor, field_offsets, type_sizes = pos, fo, sz
                break
        if anchor is None or anchor < 40:
            raise WasmFormatError('IL2CPP metadata registration not found in WASM data')
        base = anchor - 40
        words = struct.unpack_from('<14I', memory, base)

        def ptr_array(address, count):
            if count > 10000000 or address + count * 4 > len(memory):
                raise WasmFormatError('invalid WASM registration pointer array')
            return struct.unpack_from('<%dI' % count, memory, address) if count else ()

        def table(address, count, stride, fmt):
            size = count * stride
            if count > 10000000 or address + size > len(memory):
                raise WasmFormatError('invalid WASM registration table')
            return [struct.unpack_from(fmt, memory, address + i * stride)
                    for i in range(count)]

        counts = (words[0], words[2], words[4], words[6], words[8],
                  words[10], words[12])
        if counts[0] > 1000000 or counts[1] > 1000000 or \
                counts[2] > 10000000 or counts[3] > 10000000 or \
                counts[4] > 10000000:
            raise WasmFormatError('implausible WASM metadata registration counts')
        type_ptrs = ptr_array(words[7], words[6])
        types = []
        for pointer in type_ptrs:
            if pointer + 8 > len(memory):
                types.append(None)
            else:
                types.append(struct.unpack_from('<II', memory, pointer))
        fo_ptrs = ptr_array(words[11], words[10])
        parsed_offsets = []
        for index, pointer in enumerate(fo_ptrs):
            nfields = metadata.typedefs[index].field_count \
                if index < len(metadata.typedefs) else 0
            if not pointer or pointer + nfields * 4 > len(memory):
                parsed_offsets.append(None)
            else:
                parsed_offsets.append(list(struct.unpack_from(
                    '<%di' % nfields, memory, pointer)) if nfields else [])
        size_ptrs = ptr_array(words[13], words[12])
        parsed_sizes = []
        for pointer in size_ptrs:
            if not pointer or pointer + 4 > len(memory):
                parsed_sizes.append(None)
            else:
                size = struct.unpack_from('<I', memory, pointer)[0]
                parsed_sizes.append(size - 8 if size >= 8 else None)
        generic_insts = []
        for pointer in ptr_array(words[3], words[2]):
            generic_insts.append(struct.unpack_from('<II', memory, pointer)
                                 if pointer and pointer + 8 <= len(memory) else None)
        generic_method_table = table(words[5], words[4], 16, '<4i')
        method_specs = table(words[9], words[8], 12, '<3i')
        return {
            'address': base, 'words': words, 'type_ptrs': type_ptrs,
            'types': types, 'field_offsets': parsed_offsets,
            'type_sizes': parsed_sizes, 'generic_insts_list': generic_insts,
            'generic_method_table_list': generic_method_table,
            'method_specs': method_specs,
        }

    @classmethod
    def from_path(cls, path):
        with open(path, 'rb') as stream:
            data = stream.read()
        return cls.from_bytes(data)

    @classmethod
    def from_bytes(cls, data):
        if data[:2] == b'\x1f\x8b':
            data = gzip.decompress(data)
        return cls(data)


class WasmLifter:
    """Lift a conservative WASM subset and retain listings for unsupported bodies."""

    def __init__(self, il):
        self.il = il
        self.bin = il.bin
        self._field_cache = {}
        self._system_types = {}
        for type_index, type_def in enumerate(il.meta.typedefs):
            if type_def.namespace == 'System':
                self._system_types.setdefault(type_def.name, type_index)
        self.methods_by_function = {}
        self.semantic_lifted = 0
        self.listing_fallbacks = 0
        self.missing_bodies = 0
        self._metadata_init_helper_cache = {}
        self._wasm_runtime_helper_cache = {}
        for method in il.meta.methods:
            if method.addr:
                self.methods_by_function.setdefault(method.addr, []).append(method)

    def _call_label(self, function_index):
        methods = self.methods_by_function.get(function_index, ())
        labels = []
        for method in methods[:3]:
            td = (self.il.meta.typedefs[method.declaring]
                  if 0 <= method.declaring < len(self.il.meta.typedefs) else None)
            owner = td.name if td else 'Type_%d' % method.declaring
            labels.append('%s.%s' % (owner, method.name))
        return ' // ' + ', '.join(labels) if labels else ''

    _NO_IMMEDIATE = {
        0x00: 'unreachable', 0x01: 'nop', 0x05: 'else', 0x0b: 'end',
        0x0f: 'return', 0x1a: 'drop', 0x1b: 'select', 0xd1: 'ref.is_null',
        0xd3: 'ref.eq',
    }
    _NUMERIC = {
        0x45: 'i32.eqz', 0x46: 'i32.eq', 0x47: 'i32.ne',
        0x48: 'i32.lt_s', 0x49: 'i32.lt_u', 0x4a: 'i32.gt_s',
        0x4b: 'i32.gt_u', 0x4c: 'i32.le_s', 0x4d: 'i32.le_u',
        0x4e: 'i32.ge_s', 0x4f: 'i32.ge_u', 0x50: 'i64.eqz',
        0x51: 'i64.eq', 0x52: 'i64.ne', 0x53: 'i64.lt_s',
        0x54: 'i64.lt_u', 0x55: 'i64.gt_s', 0x56: 'i64.gt_u',
        0x57: 'i64.le_s', 0x58: 'i64.le_u', 0x59: 'i64.ge_s',
        0x5a: 'i64.ge_u', 0x5b: 'f32.eq', 0x5c: 'f32.ne',
        0x5d: 'f32.lt', 0x5e: 'f32.gt', 0x5f: 'f32.le', 0x60: 'f32.ge',
        0x61: 'f64.eq', 0x62: 'f64.ne', 0x63: 'f64.lt', 0x64: 'f64.gt',
        0x65: 'f64.le', 0x66: 'f64.ge',
        0x67: 'i32.clz', 0x68: 'i32.ctz', 0x69: 'i32.popcnt',
        0x6a: 'i32.add', 0x6b: 'i32.sub', 0x6c: 'i32.mul',
        0x6d: 'i32.div_s', 0x6e: 'i32.div_u', 0x6f: 'i32.rem_s',
        0x70: 'i32.rem_u', 0x71: 'i32.and', 0x72: 'i32.or',
        0x73: 'i32.xor', 0x74: 'i32.shl', 0x75: 'i32.shr_s',
        0x76: 'i32.shr_u', 0x77: 'i32.rotl', 0x78: 'i32.rotr',
        0x79: 'i64.clz', 0x7a: 'i64.ctz', 0x7b: 'i64.popcnt',
        0x7c: 'i64.add', 0x7d: 'i64.sub', 0x7e: 'i64.mul',
        0x7f: 'i64.div_s', 0x80: 'i64.div_u', 0x81: 'i64.rem_s',
        0x82: 'i64.rem_u', 0x83: 'i64.and', 0x84: 'i64.or',
        0x85: 'i64.xor', 0x86: 'i64.shl', 0x87: 'i64.shr_s',
        0x88: 'i64.shr_u', 0x89: 'i64.rotl', 0x8a: 'i64.rotr',
        0x92: 'f32.add', 0x93: 'f32.sub', 0x94: 'f32.mul', 0x95: 'f32.div',
        0xa0: 'f64.add', 0xa1: 'f64.sub', 0xa2: 'f64.mul', 0xa3: 'f64.div',
        0xa7: 'i32.wrap_i64', 0xac: 'i64.extend_i32_s',
        0xad: 'i64.extend_i32_u', 0xbc: 'i32.reinterpret_f32',
        0xbd: 'i64.reinterpret_f64', 0xbe: 'f32.reinterpret_i32',
        0xbf: 'f64.reinterpret_i64',
    }

    def _disassemble(self, function_index):
        function = self.bin.functions.get(function_index)
        if function is None:
            return ['// Function body is unavailable.']
        data = self.bin.data
        pos, end = function.body_offset, function.body_end
        output = []
        loads = {0x28:'i32.load',0x29:'i64.load',0x2a:'f32.load',0x2b:'f64.load',
                 0x2c:'i32.load8_s',0x2d:'i32.load8_u',0x2e:'i32.load16_s',
                 0x2f:'i32.load16_u',0x30:'i64.load8_s',0x31:'i64.load8_u',
                 0x32:'i64.load16_s',0x33:'i64.load16_u',0x34:'i64.load32_s',
                 0x35:'i64.load32_u'}
        stores = {0x36:'i32.store',0x37:'i64.store',0x38:'f32.store',0x39:'f64.store',
                  0x3a:'i32.store8',0x3b:'i32.store16',0x3c:'i64.store8',
                  0x3d:'i64.store16',0x3e:'i64.store32'}
        while pos < end:
            at = pos
            op = data[pos]; pos += 1
            args = ''
            if op in (0x02, 0x03, 0x04):
                value, pos = _sleb(data, pos, 33, end)
                names = {0x02:'block',0x03:'loop',0x04:'if'}
                args = ' ' + ('void' if value == -64 else hex(value & 255))
                name = names[op]
            elif op in (0x0c,0x0d,0x10,0x20,0x21,0x22,0x23,0x24,0xd2):
                value, pos = _uleb(data, pos, end)
                args = ' %d' % value
                name = {0x0c:'br',0x0d:'br_if',0x10:'call',0x20:'local.get',
                        0x21:'local.set',0x22:'local.tee',0x23:'global.get',
                        0x24:'global.set',0xd2:'ref.func'}[op]
                if op == 0x10:
                    args += self._call_label(value)
            elif op == 0x0e:
                count, pos = _uleb(data, pos, end)
                labels=[]
                for _ in range(count + 1):
                    value,pos=_uleb(data,pos,end); labels.append(str(value))
                name='br_table'; args=' ' + ', '.join(labels)
            elif op == 0x11:
                typ,pos=_uleb(data,pos,end); table,pos=_uleb(data,pos,end)
                name='call_indirect'; args=' type=%d table=%d' % (typ,table)
            elif op in loads or op in stores:
                align,pos=_uleb(data,pos,end); offset,pos=_uleb(data,pos,end)
                name=loads.get(op,stores.get(op)); args=' align=%d offset=%d' % (align,offset)
            elif op in (0x3f,0x40):
                memory,pos=_uleb(data,pos,end); name='memory.size' if op==0x3f else 'memory.grow'; args=' %d' % memory
            elif op == 0x41:
                value,pos=_sleb(data,pos,32,end); name='i32.const'; args=' %d' % value
            elif op == 0x42:
                value,pos=_sleb(data,pos,64,end); name='i64.const'; args=' %d' % value
            elif op == 0x43:
                value=struct.unpack_from('<f',data,pos)[0];pos+=4;name='f32.const';args=' %r' % value
            elif op == 0x44:
                value=struct.unpack_from('<d',data,pos)[0];pos+=8;name='f64.const';args=' %r' % value
            elif op == 0xfc:
                sub,pos=_uleb(data,pos,end); name='0xfc.%d' % sub
                if sub in (8,10,12,14):
                    x,pos=_uleb(data,pos,end); y,pos=_uleb(data,pos,end); args=' %d %d' % (x,y)
                elif sub in (9,11,13,15,16,17):
                    x,pos=_uleb(data,pos,end); args=' %d' % x
            else:
                name=self._NO_IMMEDIATE.get(op,self._NUMERIC.get(op))
                if name is None:
                    name='opcode_0x%02x' % op
            if pos > end:
                raise WasmFormatError('truncated immediate in function %d at body offset %d' % (function_index,at))
            output.append('// %04x: %s%s' % (at-function.body_offset,name,args))
        return output

    def _trivial_return(self, method, function_index):
        function = self.bin.functions.get(function_index)
        if function is None:
            return None
        data = self.bin.data[function.body_offset:function.body_end]
        try:
            if data in (b'\x0b', b'\x0f\x0b') or \
                    (data.endswith(b'\x0b') and all(op == 0x01 for op in data[:-1])):
                result_type = (self.il.types[method.return_type]
                               if 0 <= method.return_type < len(self.il.types) else None)
                if result_type is None or self.il.type_name(result_type) == 'void':
                    return []
                return ['return default(%s);' % self.il.type_name(result_type)]
            # Constant-only primitive bodies are common compiler-folded methods.
            pos = 0
            if data[pos] == 0x41:
                value, pos = _sleb(data, pos + 1, 32, len(data))
                wasm_type = 'i32'
            elif data[pos] == 0x42:
                value, pos = _sleb(data, pos + 1, 64, len(data))
                wasm_type = 'i64'
            elif data[pos] == 0x43 and len(data) >= 6:
                value = struct.unpack_from('<f', data, 1)[0]; pos = 5
                wasm_type = 'f32'
            elif data[pos] == 0x44 and len(data) >= 10:
                value = struct.unpack_from('<d', data, 1)[0]; pos = 9
                wasm_type = 'f64'
            else:
                return None
            if pos < len(data) and data[pos] == 0x0f:
                pos += 1
            if pos != len(data) - 1 or data[pos] != 0x0b:
                return None
            result_type = (self.il.types[method.return_type]
                           if 0 <= method.return_type < len(self.il.types) else None)
            if result_type is None:
                return None
            cs_type = self.il.type_name(result_type)
            if cs_type == 'void':
                return None
            if cs_type == 'bool' and wasm_type == 'i32':
                value = 'true' if value else 'false'
            elif wasm_type == 'f32':
                value = repr(value) + 'f'
            elif wasm_type == 'f64':
                value = repr(value) + 'd'
            elif wasm_type == 'i64':
                value = str(value) + 'L'
            elif cs_type not in ('int', 'uint', 'short', 'ushort', 'byte', 'sbyte', 'char'):
                return None
            return ['return %s;' % value]
        except (IndexError, ValueError, struct.error):
            return None

    def _is_metadata_init_helper(self, function_index):
        cached=self._metadata_init_helper_cache.get(function_index)
        if cached is not None:return cached
        function=self.bin.functions.get(function_index)
        if function is None or function.type_index>=len(self.bin.types) or \
                self.bin.types[function.type_index] != ((0x7f,), ()) or \
                self.methods_by_function.get(function_index):
            self._metadata_init_helper_cache[function_index]=False
            return False
        listing=self._disassemble(function_index)
        instructions=[]
        for line in listing:
            if not line.startswith('// '):continue
            try:instruction=line.split(': ',1)[1].split(' //',1)[0].strip()
            except IndexError:continue
            instructions.append(instruction)
        calls=[line for line in instructions if line.startswith('call ')]
        answer=(instructions[:3]==['local.get 0',calls[0] if calls else '', 'drop'] and
                len(calls)==1 and 'global.get 0' in instructions and
                'global.set 0' in instructions and instructions[-1]=='end')
        self._metadata_init_helper_cache[function_index]=answer
        return answer

    def _metadata_init_guard_end(self, data, start, end):
        """End offset for a compiler-only Il2CppMethodInitialized guard."""
        try:
            if start>=end or data[start]!=0x41:return None
            flag,pos=_sleb(data,start+1,32,end)
            if flag<0 or pos>=end or data[pos]!=0x2d:return None
            pos+=1;align,pos=_uleb(data,pos,end);offset,pos=_uleb(data,pos,end)
            if offset!=0 or pos>=end or data[pos]!=0x45:return None
            pos+=1
            if pos>=end or data[pos]!=0x04:return None
            block_type,pos=_sleb(data,pos+1,33,end)
            if block_type!=-64:return None
            calls=0
            while pos<end and data[pos]==0x41:
                slot,after=_sleb(data,pos+1,32,end)
                if after>=end or data[after]!=0x10:break
                target,after=_uleb(data,after+1,end)
                if not self._is_metadata_init_helper(target):return None
                if slot<0 or self.bin.va2off(slot) is None or slot+4>len(self.bin.d):return None
                calls+=1;pos=after
            if not calls:return None
            value,after=_sleb(data,pos+1,32,end) if pos<end and data[pos]==0x41 else (None,pos)
            if value!=flag:return None
            pos=after
            value,after=_sleb(data,pos+1,32,end) if pos<end and data[pos]==0x41 else (None,pos)
            if value!=1:return None
            pos=after
            if pos>=end or data[pos]!=0x3a:return None
            pos+=1;align,pos=_uleb(data,pos,end);offset,pos=_uleb(data,pos,end)
            if offset!=0:return None
            while pos<end and data[pos]==0x01:pos+=1
            if pos>=end or data[pos]!=0x0b:return None
            return pos+1
        except (IndexError,ValueError):
            return None

    def _helper_instructions(self, function_index):
        lines=self._disassemble(function_index)
        return [line.split(': ',1)[1].split(' //',1)[0].strip()
                for line in lines if line.startswith('// ') and ': ' in line]

    def _runtime_helper_kind(self, function_index):
        cached=self._wasm_runtime_helper_cache.get(function_index)
        if cached is not None:return cached
        function=self.bin.functions.get(function_index)
        if function is None or function.type_index>=len(self.bin.types) or \
                self.methods_by_function.get(function_index):
            self._wasm_runtime_helper_cache[function_index]=None
            return None
        params,results=self.bin.types[function.type_index]
        instructions=self._helper_instructions(function_index)
        calls=[line for line in instructions if line.startswith('call ')]
        kind=None
        if params==(0x7f,) and not results and len(calls)==1 and \
                instructions[:4]==['local.get 0','i32.load align=2 offset=116',
                                   'i32.eqz','if void'] and instructions[-2:]==['end','end']:
            kind='class_init'
        elif params==(0x7f,0x7f,0x7f) and not results and \
                len(instructions)==32 and instructions[:4]==['global.get 0','i32.const 16',
                    'i32.sub','local.tee 2'] and \
                'i32.load align=2 offset=20' in instructions and \
                'i32.load align=2 offset=32' in instructions and \
                'i32.load align=2 offset=12' in instructions and \
                'i64.load align=2 offset=0' in instructions and \
                'i64.load align=2 offset=8' in instructions and \
                'i64.store align=3 offset=0' in instructions and \
                'i64.store align=3 offset=8' in instructions and \
                any(line.startswith('call_indirect type=') and line.endswith('table=0')
                    for line in instructions):
            indirect=next(line for line in instructions if line.startswith('call_indirect type='))
            try:indirect_type=int(indirect.split('type=',1)[1].split()[0])
            except (ValueError,IndexError):indirect_type=-1
            if 0<=indirect_type<len(self.bin.types) and \
                    self.bin.types[indirect_type]==((0x7f,0x7f,0x7f),()):
                kind='delegate_invoke_struct'
        elif params==(0x7f,0x7f,0x7f) and not results and \
                'i32.load align=2 offset=188' in instructions and \
                'i32.load align=2 offset=192' in instructions and \
                any(line.startswith('call_indirect type=') and line.endswith('table=0')
                    for line in instructions) and len(instructions)==35:
            indirect=next(line for line in instructions if line.startswith('call_indirect type='))
            try:indirect_type=int(indirect.split('type=',1)[1].split()[0])
            except (ValueError,IndexError):indirect_type=-1
            if 0<=indirect_type<len(self.bin.types) and \
                    self.bin.types[indirect_type]==((0x7f,0x7f,0x7f),()) and \
                    'i64.load align=2 offset=0' in instructions and \
                    'i64.load align=2 offset=8' in instructions and \
                    'i64.store align=3 offset=0' in instructions and \
                    'i64.store align=3 offset=8' in instructions:
                kind='vtable_struct_dispatch'
        elif params==(0x7f,0x7f) and results==(0x7f,) and \
                instructions[:6]==['local.get 0','call 1977','local.get 1',
                                   'i32.const -1','i32.gt_s','if void'] and \
                'i32.load align=2 offset=136' in instructions and \
                'i32.store align=2 offset=12' in instructions:
            kind='array_new'
        elif params==(0x7f,0x7f) and results==(0x7f,) and \
                len(calls)==1 and len(instructions)==4 and \
                instructions[:2]==['local.get 0','local.get 1'] and \
                instructions[3]=='end' and \
                self._runtime_helper_kind(int(calls[0].split()[1]))=='array_new':
            kind='array_new'
        elif params==(0x7f,0x7f) and results==(0x7f,) and \
                instructions[:7]==['local.get 0','call 1977','local.get 0',
                                   'i32.load align=2 offset=20','i32.const 0',
                                   'i32.ge_s','if void'] and \
                'i32.load align=2 offset=128' in instructions and \
                'i32.load align=2 offset=64' in instructions and \
                'i32.load align=2 offset=32' in instructions and \
                instructions[-2:]==['local.get 4','end']:
            alloc_calls=[int(line.split()[1]) for line in calls
                         if self._runtime_helper_kind(int(line.split()[1]))=='object_new']
            if len(alloc_calls)==1:
                kind='box'
        elif params==(0x7f,0x7f) and results==(0x7f,) and \
                len(calls)==1 and len(instructions)==4 and \
                instructions[:2]==['local.get 0','local.get 1'] and \
                instructions[3]=='end' and \
                self._runtime_helper_kind(int(calls[0].split()[1]))=='box':
            kind='box'
        elif params==(0x7f,0x7f) and results==(0x7f,) and len(calls)==2 and \
                len(instructions)==18 and instructions[:8]==['block void','local.get 0','i32.eqz',
                    'if void','br 1','end','local.get 0','local.get 1'] and \
                instructions[9:14]==['local.tee 2','br_if 0','local.get 0','local.get 1',calls[1]] and \
                instructions[8]==calls[0] and instructions[14:]==['unreachable','end','local.get 2','end']:
            helper_signatures=[]
            for line in calls:
                callee=self.bin.functions.get(int(line.split()[1]))
                if callee is not None and callee.type_index<len(self.bin.types):
                    helper_signatures.append(self.bin.types[callee.type_index])
            if (((0x7f,0x7f),(0x7f,)) in helper_signatures and
                    ((0x7f,0x7f),()) in helper_signatures):
                kind='castclass'
        elif params==(0x7f,0x7f,0x7f) and not results and len(calls)==1 and \
                len(instructions)==6 and instructions[:3]==['local.get 0','local.get 1','local.get 2'] and \
                instructions[3]=='i32.const 0' and instructions[5]=='end':
            target=int(calls[0].split()[1]);target_func=self.bin.functions.get(target)
            target_ins=self._helper_instructions(target)
            target_calls=[line for line in target_ins if line.startswith('call ')]
            target_signatures=[]
            for line in target_calls:
                callee=self.bin.functions.get(int(line.split()[1]))
                if callee is not None and callee.type_index<len(self.bin.types):
                    target_signatures.append(self.bin.types[callee.type_index])
            delegate_stores={line.split('offset=')[-1] for line in target_ins
                             if 'i32.store align=2 offset=' in line}
            if (target_func is not None and target_func.type_index<len(self.bin.types) and
                    self.bin.types[target_func.type_index]==((0x7f,0x7f,0x7f,0x7f),()) and
                    { '8','12','16','20','32' }.issubset(delegate_stores) and
                    ((0x7f,),(0x7f,)) in target_signatures and
                    ((0x7f,0x7f),()) in target_signatures):
                kind='delegate_ctor'
        elif params==(0x7f,) and results==(0x7f,) and len(calls)>=3 and \
                'i32.load align=2 offset=128' in instructions:
            has_zero_fill=any(self.bin.types[self.bin.functions[int(c.split()[1])].type_index][0]
                              ==(0x7f,0x7f,0x7f) for c in calls
                              if int(c.split()[1]) in self.bin.functions)
            has_object_store=any(line=='i32.store align=2 offset=0' for line in instructions)
            if has_zero_fill and has_object_store:kind='object_new'
        elif params==(0x7f,0x7f,0x7f) and results==(0x7f,) and \
                instructions[:4]==['block void','local.get 2','i32.eqz','br_if 0'] and \
                len(instructions)>=100 and \
                instructions.count('i32.store8 align=0 offset=0')>=4 and \
                not calls and instructions[-2:]==['local.get 0','end']:
            kind='memset'
        elif params==(0x7f,0x7f) and not results and \
                instructions[:4]==['block void','local.get 1','i32.eqz','br_if 0'] and \
                instructions[-2:]==['end','end'] and 'unreachable' in instructions:
            call_signatures=[]
            for line in calls:
                target=int(line.split()[1]);callee=self.bin.functions.get(target)
                if callee is not None and callee.type_index<len(self.bin.types):
                    call_signatures.append(self.bin.types[callee.type_index])
            if (len(calls)==3 and ((0x7f,0x7f),(0x7f,)) in call_signatures and
                    ((0x7f,0x7f,0x7f,0x7f),(0x7f,)) in call_signatures and
                    ((0x7f,0x7f),()) in call_signatures and
                    'i32.load align=2 offset=32' in instructions):
                kind='array_store_check'
        self._wasm_runtime_helper_cache[function_index]=kind
        return kind

    def _recognized_exception_throw(self,method,function_index):
        if method.name!='System.Collections.IEnumerator.Reset':return None
        if self.il.type_name(self.il.types[method.return_type])!='void' or self.il.meta.method_params(method):
            return None
        instructions=self._helper_instructions(function_index)
        if instructions is None or len(instructions)!=12:return None
        if (not instructions[0].startswith('i32.const ') or instructions[1:5]!=
                ['call 610','call 612','local.tee 0','i32.const 0'] or
                not instructions[5].startswith('call ') or instructions[6]!='local.get 0' or
                not instructions[7].startswith('i32.const ') or instructions[8:12]!=
                ['call 610','call 613','unreachable','end']):return None
        try:
            type_slot=self.il.decode_slot(int(instructions[0].split()[-1],0))
            method_slot=self.il.decode_slot(int(instructions[7].split()[-1],0))
            ctor_function=int(instructions[5].split()[-1],0)
        except (IndexError,TypeError,ValueError):return None
        exception_type=type_slot.get('type') if type_slot.get('kind')==1 else None
        exception_td=type_slot.get('td') if exception_type is not None else None
        if (exception_td is None or method_slot.get('kind')!=3 or
                method_slot.get('method')!=method.index):return None
        exception_base=self._system_types.get('Exception');owner=exception_td;seen=set();is_exception=False
        for _ in range(64):
            if owner==exception_base:is_exception=True;break
            if owner is None or owner in seen or not 0<=owner<len(self.il.meta.typedefs):break
            seen.add(owner);owner_def=self.il.meta.typedefs[owner];parent=owner_def.parent
            owner=(self.il.td_of_ty(self.il.types[parent]) if 0<=parent<len(self.il.types) else None)
        if not is_exception:return None
        constructors=self.methods_by_function.get(ctor_function,())
        if len(constructors)!=1:return None
        constructor=constructors[0]
        if (constructor.name!='.ctor' or constructor.is_static or constructor.generic_container!=-1 or
                constructor.declaring!=exception_td or self.il.meta.method_params(constructor) or
                self.il.type_name(self.il.types[constructor.return_type])!='void'):
            return None
        ctor_function_info=self.bin.functions.get(ctor_function)
        if (ctor_function_info is None or ctor_function_info.type_index>=len(self.bin.types) or
                self.bin.types[ctor_function_info.type_index]!=((0x7f,0x7f),())):return None
        for helper_index,signature in ((610,((0x7f,),(0x7f,))),
                                       (612,((0x7f,),(0x7f,))),
                                       (613,((0x7f,0x7f),()))):
            helper=self.bin.functions.get(helper_index)
            if helper is None or helper.type_index>=len(self.bin.types) or self.bin.types[helper.type_index]!=signature:
                return None
        if self._helper_instructions(613)!=[
                'local.get 0','i32.const 0','i32.store align=2 offset=28',
                'local.get 0','i32.const 0','i32.store align=2 offset=32',
                'local.get 0','local.get 1','call 1069','unreachable','end']:
            return None
        exception_name=self.il.type_name(exception_type)
        if not exception_name or exception_name=='object':return None
        return ['throw new %s();'%exception_name]

    def _linear_lift(self, method, function_index, typedef):
        function = self.bin.functions.get(function_index)
        if function is None or function.type_index >= len(self.bin.types):
            return None
        params, results = self.bin.types[function.type_index]
        method_params = self.il.meta.method_params(method)
        recognized_throw=self._recognized_exception_throw(method,function_index)
        if recognized_throw is not None:return recognized_throw
        result = self.il.types[method.return_type] if 0 <= method.return_type < len(self.il.types) else None
        result_name = self.il.type_name(result) if result else 'void'
        simple = {'System.Void':'v','void':'v','System.Boolean':'i','bool':'i',
                  'System.Byte':'i','byte':'i','System.SByte':'i','sbyte':'i',
                  'System.Int16':'i','short':'i','System.UInt16':'i','ushort':'i',
                  'System.Char':'i','char':'i','System.Int32':'i','int':'i',
                  'System.UInt32':'i','uint':'i','System.Int64':'j','long':'j',
                  'System.UInt64':'j','ulong':'j','System.Single':'f','float':'f',
                  'System.Double':'d','double':'d'}
        enum_underlying_cache={}
        def enum_underlying(type_tuple):
            if type_tuple is None or self.il._type_enum(type_tuple)!=0x11:return None
            type_index=self.il.td_of_ty(type_tuple)
            if type_index is None or not 0<=type_index<len(self.il.meta.typedefs):return None
            if type_index in enum_underlying_cache:return enum_underlying_cache[type_index]
            result=None
            typedef_def=self.il.meta.typedefs[type_index]
            for field_index in range(typedef_def.field_start,typedef_def.field_start+typedef_def.field_count):
                if not 0<=field_index<len(self.il.meta.fields):continue
                field_def=self.il.meta.fields[field_index]
                if field_def.name!='value__' or not 0<=field_def.type<len(self.il.types):continue
                underlying_type=self.il.types[field_def.type]
                underlying_name=self.il.type_name(underlying_type)
                underlying_letter=simple.get(underlying_name)
                if underlying_letter in ('i','j'):
                    result=(underlying_letter,underlying_name)
                break
            enum_underlying_cache[type_index]=result
            return result

        value_type_cache={}
        def value_type_info(type_tuple):
            if type_tuple is None or ((type_tuple[1] >> 29) & 1):return None
            if type_tuple in value_type_cache:return value_type_cache[type_tuple]
            result=None
            if self.il._type_enum(type_tuple) in (0x11,0x15) and enum_underlying(type_tuple) is None:
                type_index=self.il.td_of_ty(type_tuple)
                if type_index is not None and 0<=type_index<len(self.il.meta.typedefs) and \
                        self.il.meta.typedefs[type_index].is_valuetype:
                    size=(self.il.type_sizes[type_index]
                          if 0<=type_index<len(self.il.type_sizes) else None)
                    if isinstance(size,int) and 0<size<=256:
                        result={'td':type_index,'size':size,'type':type_tuple}
            value_type_cache[type_tuple]=result
            return result

        def reference_type_info(type_tuple):
            if type_tuple is None or ((type_tuple[1] >> 29) & 1):
                return None
            enum = self.il._type_enum(type_tuple)
            type_index = None
            if enum == 0x12:
                type_index = (self.il._system_object_td() if type_tuple[0] == 0
                              else type_tuple[0])
            elif enum == 0x1c:
                type_index = self.il._system_object_td()
            elif enum == 0x0e:
                type_index = self._system_types.get('String')
            elif enum in (0x14, 0x1d):
                type_index = self._system_types.get('Array')
            elif enum == 0x15:
                type_index = self.il.td_of_ty(type_tuple)
                if type_index is None or self.il.meta.typedefs[type_index].is_valuetype:
                    return None
            else:
                return None
            if type_index is not None and not (0 <= type_index < len(self.il.meta.typedefs)):
                type_index = None
            return (True, type_index)

        def managed_type(type_tuple):
            if type_tuple is None or ((type_tuple[1] >> 29) & 1):
                return None
            name = self.il.type_name(type_tuple)
            letter = simple.get(name)
            if letter is not None:
                return letter
            enum_info=enum_underlying(type_tuple)
            if enum_info is not None:return enum_info[0]
            return 'r' if reference_type_info(type_tuple) is not None else None

        def wasm_valtype(kind):
            return {'i':0x7f,'r':0x7f,'j':0x7e,'f':0x7d,'d':0x7c}.get(kind)

        result_kind = managed_type(result)
        result_struct = value_type_info(result)
        if result_kind is None and result_struct is None:
            return None
        result_reference = result_kind == 'r'
        result_wasm = 'i' if result_reference else ('v' if result_struct is not None else result_kind)
        function_return_statement='return __wasmReturn;' if result_struct is not None else 'return;'
        expected_results = () if result_wasm == 'v' else ({'i':0x7f,'j':0x7e,'f':0x7d,'d':0x7c}[result_wasm],)
        if tuple(results) != tuple(expected_results):
            return None
        arg_base = 0 if method.is_static else 1
        hidden_sret = 1 if result_struct is not None else 0
        if len(params) < hidden_sret + arg_base + len(method_params):
            return None
        local_exprs = {}
        if hidden_sret:
            local_exprs[0]=('__wasmReturnPtr',0x7f)
        reference_exprs, bool_exprs, call_exprs = set(), set(), set()
        boolean_value_exprs=set()
        reference_type_by_expr = {}
        reference_type_tuple_by_expr = {}
        value_type_by_expr = {}
        enum_type_by_expr = {}
        usage_expr_by_expr = {}
        wasm_string_slot_by_expr = {}
        wasm_typeinfo_by_expr = {}
        wasm_static_base_by_expr = {}
        managed_byref_pointer_by_expr = {}
        allocated_exprs = set()
        allocated_locals = set()
        local_cs_types = {}
        local_parameter_types = {}
        local_aliases_by_type = {}
        extra_local_decls = {}
        from il2cpp.names import safe_ident, sanitize
        struct_parameter_pointer_exprs=[]
        byref_parameter_pointer_exprs=[]
        byref_parameter_exprs=set()
        if not method.is_static:
            local_exprs[hidden_sret] = ('this', 0x7f)
            this_type_tuple=(typedef.index,(0x11 if typedef.is_valuetype else 0x12) << 16)
            reference_type_by_expr['this'] = typedef.index
            reference_type_tuple_by_expr['this'] = this_type_tuple
            if typedef.is_valuetype:
                struct_parameter_pointer_exprs.append(('this',this_type_tuple))
            else:
                reference_exprs.add('this')
        for index, param in enumerate(method_params):
            ptype = self.il.types[param.type] if 0 <= param.type < len(self.il.types) else None
            pname = self.il.type_name(ptype) if ptype else ''
            is_byref=bool(ptype is not None and ((ptype[1] >> 29) & 1))
            value_ptype=((ptype[0],ptype[1] & ~(1 << 29)) if is_byref else ptype)
            letter = managed_type(value_ptype)
            param_struct=value_type_info(value_ptype)
            ref_info = reference_type_info(value_ptype) if letter == 'r' else None
            ref_type = ref_info[1] if ref_info is not None else None
            if letter is None and param_struct is None:
                return None
            wasm_type = 0x7f if is_byref or param_struct is not None else wasm_valtype(letter)
            local_index = hidden_sret + arg_base + index
            if local_index >= len(params) or params[local_index] != wasm_type:
                return None
            param_name=safe_ident(param.name)
            local_exprs[local_index] = (param_name, wasm_type)
            local_parameter_types[local_index] = pname
            if is_byref:byref_parameter_exprs.add(param_name)
            if param_struct is not None:
                struct_parameter_pointer_exprs.append((param_name,value_ptype))
            elif is_byref:
                byref_parameter_pointer_exprs.append((param_name,value_ptype))
            if letter == 'r':
                reference_exprs.add(param_name)
                if ref_type is not None:
                    reference_type_by_expr[param_name]=ref_type
                reference_type_tuple_by_expr[param_name]=value_ptype
            if pname in ('bool','System.Boolean'):
                bool_exprs.add(param_name)
        # A trailing method-info pointer is part of Unity's ABI and remains opaque.
        if len(params) != hidden_sret + arg_base + len(method_params) + 1:
            return None
        wasm_methodinfo_index=hidden_sret+arg_base+len(method_params)
        wasm_param_local_indices=[]
        if wasm_methodinfo_index<len(params):
            local_exprs[wasm_methodinfo_index]=('__wasmParamLocal%d'%wasm_methodinfo_index,
                                                params[wasm_methodinfo_index])
            wasm_param_local_indices.append(wasm_methodinfo_index)
        wasm_local_base = len(params)
        for index, valtype in enumerate(function.locals):
            if valtype not in (0x7f,0x7e,0x7d,0x7c):
                return None
            local_exprs[wasm_local_base + index] = ('__wasmLocal%d' % index, valtype)
        data = self.bin.data
        pos, end = function.body_offset, function.body_end
        stack, statements = [], []
        control, label_index = [], 0
        used_control_flow = False
        stack_pointer_supported = (len(self.bin.global_types) == 1 and
                                   self.bin.global_types[0] == (0x7f, 1) and
                                   len(self.bin.global_initial_values) == 1 and
                                   isinstance(self.bin.global_initial_values[0], int))
        initial_stack_pointer = (self.bin.global_initial_values[0]
                                 if stack_pointer_supported else None)
        current_stack_pointer = initial_stack_pointer
        stack_address_by_expr = {}
        stack_pointer_locals = set()
        wasm_class_ptr_by_expr = {}
        managed_struct_pointer_by_expr = {}
        if result_struct is not None:
            managed_struct_pointer_by_expr['__wasmReturnPtr']=(result,'__wasmReturn',0,True)
        for parameter_expr,parameter_type in struct_parameter_pointer_exprs:
            managed_struct_pointer_by_expr[parameter_expr]=(parameter_type,parameter_expr,0,False)
        for parameter_expr,parameter_type in byref_parameter_pointer_exprs:
            managed_byref_pointer_by_expr[parameter_expr]=(parameter_type,parameter_expr)
        vtable_slot_by_expr = {}
        delegate_field_by_expr = {}
        delegate_field_index = 0
        local_symbolic_values = {}
        reused_param_locals = {}
        def snapshot_local_values():
            return dict(local_symbolic_values)
        def restore_local_values(values):
            local_symbolic_values.clear();local_symbolic_values.update(values)
        def mark_current_if_terminated():
            for frame in reversed(control):
                if frame['kind']=='if':
                    frame['arm_terminated']=True
                    return
        pending_virtual_values = {}
        pending_virtual_index = 0
        stack_slots = {}
        zeroed_stack_ranges = []
        stack_structs = {}
        stack_struct_chunks = {}
        managed_struct_chunk_records = {}
        managed_field_struct_copies = {}
        array_struct_records = {}
        wasm_array_scaled_index_by_expr = {}
        wasm_array_element_ptr_by_expr = {}
        wasm_managed_pointer_by_expr = {}
        stack_struct_copies = {}
        stack_lane_values = {}
        struct_call_records = []
        struct_chunk_index = 0
        def stack_address(value):
            name='__wasm_stack_%d' % value
            stack_address_by_expr[name]=value
            return name
        def literal_int(value):
            try:return int(value,0)
            except (TypeError,ValueError):return None
        def stack_range_zeroed(address,size):
            return (address is not None and size is not None and
                    any(start<=address and address+size<=stop for start,stop in zeroed_stack_ranges))
        def byref_storage_width(type_tuple,letter):
            enum_info=enum_underlying(type_tuple)
            name=enum_info[1] if enum_info is not None else self.il.type_name(type_tuple)
            width={'bool':1,'System.Boolean':1,'byte':1,'System.Byte':1,'sbyte':1,
                   'System.SByte':1,'short':2,'System.Int16':2,'ushort':2,
                   'System.UInt16':2,'char':2,'System.Char':2}.get(name)
            if width is not None:return width
            return {'i':4,'j':8,'f':4,'d':8,'r':4}.get(letter)
        def wasm_string_slot_value(expression):
            known=wasm_string_slot_by_expr.get(expression)
            if known is not None:return known
            address=literal_int(expression)
            if address is None:return None
            usage=self.il.decode_slot(address)
            return usage.get('text') if usage is not None and usage.get('kind')==5 else None
        def struct_pointer_member(expr):
            pointer=managed_struct_pointer_by_expr.get(expr)
            if pointer is None:return None
            owner_type,owner_expr,physical_offset,_=pointer
            if physical_offset==0:return owner_expr,owner_type
            field=struct_field_at(owner_type,physical_offset)
            if field is not None:return owner_expr+'.'+field[0],field[7]
            owner_td=self.il.td_of_ty(owner_type)
            value_field=value_field_at(owner_td,physical_offset+8)
            if value_field is not None:return owner_expr+'.'+value_field[0],value_field[1]
            return None
        def receiver_is_type(expr,declaring):
            owner=reference_type_by_expr.get(expr)
            if owner is None:
                value_type=value_type_by_expr.get(expr)
                if value_type is not None:owner=self.il.td_of_ty(value_type)
            if owner is None:
                struct_pointer=managed_struct_pointer_by_expr.get(expr)
                if struct_pointer is not None:
                    member=struct_pointer_member(expr)
                    owner=self.il.td_of_ty(member[1] if member is not None else struct_pointer[0])
            if owner is None:
                address=stack_address_by_expr.get(expr)
                record=stack_structs.get(address) if address is not None else None
                if record is not None:owner=record.get('td')
            visited=set()
            for _ in range(64):
                if owner==declaring:return True
                if owner is None or owner in visited or not 0<=owner<len(self.il.meta.typedefs):return False
                visited.add(owner)
                parent=self.il.meta.typedefs[owner].parent
                owner=self.il.td_of_ty(self.il.types[parent]) if 0<=parent<len(self.il.types) else None
            return False
        def is_delegate_type(type_tuple):
            owner=self.il.td_of_ty(type_tuple) if type_tuple is not None else None
            visited=set()
            for _ in range(64):
                if owner is None or owner in visited or not 0<=owner<len(self.il.meta.typedefs):return False
                visited.add(owner);definition=self.il.meta.typedefs[owner]
                if definition.namespace=='System' and definition.name in ('Delegate','MulticastDelegate'):
                    return True
                parent=definition.parent
                owner=self.il.td_of_ty(self.il.types[parent]) if 0<=parent<len(self.il.types) else None
            return False
        def expression_assignable_to(expr,expected_type):
            if expr=='0':return True
            if expr in pending_virtual_values:
                pending=pending_virtual_values[expr]
                if pending.get('resolved') is not None:
                    return expression_assignable_to(pending['resolved'][0],expected_type)
                return any(expression_assignable_type(self.il.types[c.return_type],expected_type)
                           for c in pending['candidates'] if 0<=c.return_type<len(self.il.types))
            actual_type=reference_type_tuple_by_expr.get(expr)
            if actual_type is None:
                actual_td=reference_type_by_expr.get(expr)
                actual_type=(actual_td,0x12 << 16) if actual_td is not None else None
            return expression_assignable_type(actual_type,expected_type)
        def expression_assignable_type(actual_type,expected_type):
            if actual_type is None or expected_type is None:return False
            actual_info=reference_type_info(actual_type)
            expected_info=reference_type_info(expected_type)
            if actual_info is None or expected_info is None:return False
            expected_td=expected_info[1]
            if expected_td is None:return False
            expected_generic=self.il._type_enum(expected_type)==0x15
            expected_key=self.il._closed_type_key(expected_type) if expected_generic else None
            pending_types=[actual_type]
            visited=set()
            for _ in range(128):
                if not pending_types:break
                current=pending_types.pop()
                key=self.il._closed_type_key(current)
                marker=key if key is not None else (current[0],self.il._type_enum(current))
                if marker in visited:continue
                visited.add(marker)
                current_td=self.il.td_of_ty(current)
                if current_td is None:
                    current_info=reference_type_info(current)
                    if current_info is not None and current_info[1] is not None:
                        current_td=current_info[1]
                        current=(current_td,0x12 << 16)
                if current_td==expected_td:
                    if not expected_generic:return True
                    if expected_key is not None and key==expected_key:return True
                if current_td is None or not 0<=current_td<len(self.il.meta.typedefs):continue
                current_def=self.il.meta.typedefs[current_td]
                class_args=(self.il._generic_inst_args(current)
                            if self.il._type_enum(current)==0x15 else None)
                if 0<=current_def.parent<len(self.il.types):
                    parent_type=self.il.types[current_def.parent]
                    if class_args:parent_type=self.il._subst_closed(parent_type,class_args,None)
                    if parent_type is not None:pending_types.append(parent_type)
                for interface_pos in range(current_def.interfaces_start,
                                            current_def.interfaces_start+current_def.interfaces_count):
                    if not 0<=interface_pos<len(self.il.meta.interfaces):continue
                    interface_index=self.il.meta.interfaces[interface_pos]
                    if not 0<=interface_index<len(self.il.types):continue
                    interface_type=self.il.types[interface_index]
                    if class_args:interface_type=self.il._subst_closed(interface_type,class_args,None)
                    if interface_type is not None:pending_types.append(interface_type)
            return False
        def slot_type(op):
            return {0x28:0x7f,0x29:0x7e,0x2a:0x7d,0x2b:0x7c,
                    0x2c:0x7f,0x2d:0x7f,0x2e:0x7f,0x2f:0x7f,
                    0x30:0x7e,0x31:0x7e,0x32:0x7e,0x33:0x7e,
                    0x34:0x7e,0x35:0x7e}.get(op)
        def memory_width(op):
            return {0x28:4,0x29:8,0x2a:4,0x2b:8,0x2c:1,0x2d:1,
                    0x2e:2,0x2f:2,0x30:1,0x31:1,0x32:2,0x33:2,
                    0x34:4,0x35:4,0x36:4,0x37:8,0x38:4,0x39:8,
                    0x3a:1,0x3b:2,0x3c:1,0x3d:2,0x3e:4}.get(op)
        def slot_loads(store_op):
            return {0x36:(0x28,),0x37:(0x29,),0x38:(0x2a,),0x39:(0x2b,),
                    0x3a:(0x2d,),0x3b:(0x2f,),0x3c:(0x31,),
                    0x3d:(0x33,),0x3e:(0x35,)}.get(store_op,())
        def emit(line):
            statements.append(line)
        def new_label(kind):
            nonlocal label_index
            label_index += 1
            return '__wasm_%s_%d' % (kind, label_index)
        def branch_target(depth):
            if depth == len(control) and result_wasm == 'v':
                return '__wasm_function_return'
            if depth >= len(control):
                return None
            frame = control[-1 - depth]
            return frame['head'] if frame['kind'] == 'loop' else frame['end']
        type_names = {0x7f:'int',0x7e:'long',0x7d:'float',0x7c:'double'}
        def wasm_condition(expression):
            if (expression in reference_exprs or expression in reference_type_by_expr or
                    expression in reference_type_tuple_by_expr):
                return '(%s != null)'%expression
            if expression in bool_exprs or expression in boolean_value_exprs or expression in ('true','false'):
                return expression
            if expression.startswith('('):return expression
            return '(%s != 0)'%expression
        def wasm_copysign(left,right,is64):
            if is64:
                left_bits='global::System.BitConverter.ToInt64(global::System.BitConverter.GetBytes(%s),0)'%left
                right_bits='global::System.BitConverter.ToInt64(global::System.BitConverter.GetBytes(%s),0)'%right
                bits='((%s) & 9223372036854775807L) | ((%s) & unchecked((long)0x8000000000000000UL))'%(left_bits,right_bits)
                return 'global::System.BitConverter.ToDouble(global::System.BitConverter.GetBytes(%s),0)'%bits
            left_bits='global::System.BitConverter.ToInt32(global::System.BitConverter.GetBytes(%s),0)'%left
            right_bits='global::System.BitConverter.ToInt32(global::System.BitConverter.GetBytes(%s),0)'%right
            bits='((%s) & 2147483647) | ((%s) & unchecked((int)0x80000000))'%(left_bits,right_bits)
            return 'global::System.BitConverter.ToSingle(global::System.BitConverter.GetBytes(%s),0)'%bits
        def block_result_expression(expression,wasm_type):
            if wasm_type!=0x7f:return expression
            if (expression in reference_exprs or expression in reference_type_by_expr or
                    expression in reference_type_tuple_by_expr or expression in allocated_exprs or
                    expression in allocated_locals or expression in pending_virtual_values or
                    expression in managed_struct_pointer_by_expr or expression in wasm_typeinfo_by_expr or
                    expression in wasm_static_base_by_expr or expression in usage_expr_by_expr or
                    expression in enum_type_by_expr):return None
            if expression in bool_exprs or expression in boolean_value_exprs:
                return '(%s ? 1 : 0)'%expression
            return expression
        def fields_for_type(type_index):
            cached=self._field_cache.get(type_index)
            if cached is not None:return cached
            fields={}
            if not (0<=type_index<len(self.il.meta.typedefs)):
                self._field_cache[type_index]=fields;return fields
            td_fields=self.il.meta.typedefs[type_index]
            try:
                offsets=self.il.field_offsets[type_index]
                visible=self.il.field_offset_map(type_index) or {}
                for field_index,offset in enumerate(offsets or ()):
                    absolute=td_fields.field_start+field_index
                    if offset not in visible or absolute>=len(self.il.meta.fields):continue
                    field_def=self.il.meta.fields[absolute]
                    ftype=self.il.types[field_def.type] if 0<=field_def.type<len(self.il.types) else None
                    fname=self.il.type_name(ftype) if ftype else ''
                    letter=simple.get(fname)
                    enum_info=enum_underlying(ftype)
                    scalar_name=enum_info[1] if enum_info is not None else fname
                    if letter is None and enum_info is not None:letter=enum_info[0]
                    ref_info=reference_type_info(ftype)
                    is_ref=letter is None and ref_info is not None
                    if letter is None and not is_ref:continue
                    fwasm=0x7f if is_ref else {'i':0x7f,'j':0x7e,'f':0x7d,'d':0x7c}[letter]
                    narrow={
                        'bool':(0x2d,0x3a),'System.Boolean':(0x2d,0x3a),
                        'byte':(0x2d,0x3a),'System.Byte':(0x2d,0x3a),
                        'sbyte':(0x2c,0x3a),'System.SByte':(0x2c,0x3a),
                        'short':(0x2e,0x3b),'System.Int16':(0x2e,0x3b),
                        'ushort':(0x2f,0x3b),'System.UInt16':(0x2f,0x3b),
                        'char':(0x2f,0x3b),'System.Char':(0x2f,0x3b),
                    }
                    load_op,store_op=narrow.get(scalar_name,({0x7f:0x28,0x7e:0x29,0x7d:0x2a,0x7c:0x2b}[fwasm],
                                                        {0x7f:0x36,0x7e:0x37,0x7d:0x38,0x7c:0x39}[fwasm]))
                    from il2cpp.csharp import source_field_name
                    from il2cpp.names import sanitize
                    field_name=safe_ident(sanitize(source_field_name(self.il,absolute)))
                    fields[offset]=(field_name,fname,fwasm,is_ref,ref_info[1] if is_ref else None,load_op,store_op,ftype)
            except (IndexError,TypeError):
                fields={}
            self._field_cache[type_index]=fields
            parent_type=td_fields.parent
            parent_index=(self.il.td_of_ty(self.il.types[parent_type])
                if 0<=parent_type<len(self.il.types) else None)
            if parent_index is not None and parent_index!=type_index:
                inherited=fields_for_type(parent_index)
                public_offsets=set();owner=parent_index;seen=set()
                from il2cpp.csharp import field_attrs
                for _ in range(64):
                    if owner is None or owner in seen or not 0<=owner<len(self.il.meta.typedefs):break
                    seen.add(owner);owner_def=self.il.meta.typedefs[owner]
                    owner_offsets=self.il.field_offsets[owner] if owner<len(self.il.field_offsets) else None
                    for owner_field_index,owner_offset in enumerate(owner_offsets or ()):
                        absolute=owner_def.field_start+owner_field_index
                        if (owner_offset not in (self.il.field_offset_map(owner) or {}) or
                                absolute>=len(self.il.meta.fields)):continue
                        if field_attrs(self.il,self.il.meta.fields[absolute])&7==6:
                            public_offsets.add(owner_offset)
                    ancestor_type=owner_def.parent
                    owner=(self.il.td_of_ty(self.il.types[ancestor_type])
                           if 0<=ancestor_type<len(self.il.types) else None)
                for inherited_offset,inherited_field in inherited.items():
                    if inherited_offset in public_offsets:fields.setdefault(inherited_offset,inherited_field)
            return fields
        def value_field_at(type_index,field_offset):
            if type_index is None or not 0<=type_index<len(self.il.meta.typedefs):return None
            type_def=self.il.meta.typedefs[type_index]
            offsets=self.il.field_offsets[type_index] if type_index<len(self.il.field_offsets) else None
            visible=self.il.field_offset_map(type_index) or {}
            if offsets is None:return None
            matches=[]
            for field_index,offset in enumerate(offsets):
                if offset!=field_offset or offset not in visible:continue
                absolute=type_def.field_start+field_index
                if absolute>=type_def.field_start+type_def.field_count or absolute>=len(self.il.meta.fields):continue
                field_def=self.il.meta.fields[absolute]
                from il2cpp.csharp import field_attrs,source_field_name
                if type_index!=typedef.index and (field_attrs(self.il,field_def)&7)!=6:continue
                field_type=self.il.types[field_def.type] if 0<=field_def.type<len(self.il.types) else None
                info=value_type_info(field_type)
                if info is None:continue
                name=safe_ident(sanitize(source_field_name(self.il,absolute)))
                matches.append((name,field_type,info))
            return matches[0] if len(matches)==1 else None
        def value_field_covering(type_index,physical_offset):
            if type_index is None or not 0<=type_index<len(self.il.meta.typedefs):return None
            offsets=self.il.field_offsets[type_index] if type_index<len(self.il.field_offsets) else None
            if offsets is None:return None
            matches=[]
            for field_offset in set(offsets):
                if not isinstance(field_offset,int) or field_offset>physical_offset:continue
                field=value_field_at(type_index,field_offset)
                if field is None:continue
                if field_offset<=physical_offset<field_offset+field[2]['size']:
                    matches.append((field[0],field[1],field[2],field_offset))
            return matches[0] if len(matches)==1 else None
        direct_property_cache={}
        def direct_property_at(type_index,field_offset,load_op,load_type):
            key=(type_index,field_offset,load_op,load_type)
            if key in direct_property_cache:return direct_property_cache[key]
            result=None;hierarchy=[];owner=type_index
            for _ in range(64):
                if owner is None or owner in hierarchy or not 0<=owner<len(self.il.meta.typedefs):break
                hierarchy.append(owner);owner_def=self.il.meta.typedefs[owner]
                parent=owner_def.parent
                owner=self.il.td_of_ty(self.il.types[parent]) if 0<=parent<len(self.il.types) else None
            load_names={0x28:'i32.load',0x29:'i64.load',0x2a:'f32.load',0x2b:'f64.load',
                0x2c:'i32.load8_s',0x2d:'i32.load8_u',0x2e:'i32.load16_s',0x2f:'i32.load16_u',
                0x30:'i64.load8_s',0x31:'i64.load8_u',0x32:'i64.load16_s',0x33:'i64.load16_u',
                0x34:'i64.load32_s',0x35:'i64.load32_u'}
            load_name=load_names.get(load_op)
            if load_name is not None:
                for owner_index in hierarchy:
                    owner_def=self.il.meta.typedefs[owner_index];matches=[]
                    for method_index in range(owner_def.method_start,owner_def.method_start+owner_def.method_count):
                        if not 0<=method_index<len(self.il.meta.methods):continue
                        candidate=self.il.meta.methods[method_index]
                        if (candidate.is_static or candidate.generic_container!=-1 or candidate.flags&7!=6 or
                                not candidate.name.startswith('get_') or self.il.meta.method_params(candidate)):continue
                        function=self.bin.functions.get(candidate.addr)
                        if function is None or function.type_index>=len(self.bin.types):continue
                        signature_params,signature_results=self.bin.types[function.type_index]
                        if signature_params!=(0x7f,0x7f) or signature_results!=(load_type,):continue
                        instructions=self._helper_instructions(candidate.addr)
                        if (instructions is None or len(instructions)!=3 or instructions[0]!='local.get 0' or
                                instructions[-1]!='end' or not instructions[1].startswith(load_name+' ') or
                                not instructions[1].endswith('offset=%d'%field_offset)):continue
                        relative=candidate.index-owner_def.method_start
                        for prop_index in range(owner_def.property_start,owner_def.property_start+owner_def.property_count):
                            if not 0<=prop_index<len(self.il.meta.properties):continue
                            row=self.il.meta.properties[prop_index]
                            if row[1]!=relative:continue
                            prop_name=self.il.meta.getstr(row[0])
                            if prop_name and '.' not in prop_name:
                                matches.append((safe_ident(prop_name),self.il.types[candidate.return_type]))
                    if matches:
                        if len(matches)==1:result=matches[0]
                        break
            direct_property_cache[key]=result
            return result
        def struct_field_at(type_tuple,physical_offset):
            info=value_type_info(type_tuple)
            if info is None:return None
            td_index=info['td'];type_def=self.il.meta.typedefs[td_index]
            offsets=self.il.field_offsets[td_index] if td_index<len(self.il.field_offsets) else None
            if offsets is None:return None
            matches=[]
            for field_offset,field in fields_for_type(td_index).items():
                if field_offset-8!=physical_offset:continue
                absolute=type_def.field_start+next((i for i,off in enumerate(offsets)
                    if off==field_offset),-1)
                if absolute<type_def.field_start or absolute>=type_def.field_start+type_def.field_count or \
                        absolute>=len(self.il.meta.fields):continue
                from il2cpp.csharp import field_attrs
                if td_index!=typedef.index and (field_attrs(self.il,self.il.meta.fields[absolute])&7)!=6:continue
                matches.append(field)
            return matches[0] if len(matches)==1 else None
        def sret_lvalue(pointer_expr,expected_type):
            destination=managed_struct_pointer_by_expr.get(pointer_expr)
            if destination is None:return None
            owner_type,owner_expr,physical_offset,_=destination
            if physical_offset==0 and self.il._closed_type_key(owner_type)==self.il._closed_type_key(expected_type):
                return owner_expr
            field=struct_field_at(owner_type,physical_offset)
            if field is not None and self.il._closed_type_key(field[7])==self.il._closed_type_key(expected_type):
                return owner_expr+'.'+field[0]
            return None
        def emit_sret_store(owner_type,owner_expr,physical_offset,store_op,value,value_type):
            store_types={0x36:0x7f,0x37:0x7e,0x38:0x7d,0x39:0x7c,
                         0x3a:0x7f,0x3b:0x7f,0x3c:0x7e,0x3d:0x7e,0x3e:0x7e}
            store_type=store_types.get(store_op);width=memory_width(store_op)
            field=struct_field_at(owner_type,physical_offset)
            if field is not None and store_type is not None and field[2]==store_type and \
                    field[6]==store_op and value_type==store_type:
                if value in pending_virtual_values:
                    resolved=resolve_pending_virtual(value,field[7])
                    if resolved is None:return False
                    value=resolved[0]
                if field[3]:
                    if value=='0':value='null'
                    elif value not in reference_exprs or not expression_assignable_to(value,field[7]):return False
                elif field[1] in ('bool','System.Boolean'):
                    if value not in bool_exprs and value not in ('true','false'):value='(%s != 0)'%value
                elif field[1] in ('byte','System.Byte','sbyte','System.SByte','short','System.Int16','ushort','System.UInt16','char','System.Char'):
                    cast={'System.Byte':'byte','System.SByte':'sbyte','System.Int16':'short','System.UInt16':'ushort','System.Char':'char'}.get(field[1],field[1])
                    value='(%s)(%s)'%(cast,value)
                elif enum_underlying(field[7]) is not None:
                    value='(%s)(%s)'%(field[1],value)
                emit('%s.%s = %s;'%(owner_expr,field[0],value));return True
            if width!=8 or store_op not in (0x37,0x39) or value_type not in (0x7e,0x7c):return False
            bytes_expr='global::System.BitConverter.GetBytes(%s)'%value
            for lane_offset in (0,4):
                lane_field=struct_field_at(owner_type,physical_offset+lane_offset)
                if lane_field is None or lane_field[3] or lane_field[2] not in (0x7f,0x7d) or lane_field[6]!=0x36:return False
                if lane_field[2]==0x7d:
                    lane_value='global::System.BitConverter.ToSingle(%s, %d)'%(bytes_expr,lane_offset)
                else:
                    lane_value='global::System.BitConverter.ToInt32(%s, %d)'%(bytes_expr,lane_offset)
                    if lane_field[1] in ('bool','System.Boolean'):lane_value='(%s != 0)'%lane_value
                    elif enum_underlying(lane_field[7]) is not None:lane_value='(%s)(%s)'%(lane_field[1],lane_value)
                    elif lane_field[1] in ('byte','System.Byte','sbyte','System.SByte','short','System.Int16','ushort','System.UInt16','char','System.Char'):
                        cast={'System.Byte':'byte','System.SByte':'sbyte','System.Int16':'short','System.UInt16':'ushort','System.Char':'char'}.get(lane_field[1],lane_field[1])
                        lane_value='(%s)(%s)'%(cast,lane_value)
                emit('%s.%s = %s;'%(owner_expr,lane_field[0],lane_value))
            return True
        fields_by_offset=fields_for_type(typedef.index)
        def recover_stack_struct(address,type_tuple):
            info=value_type_info(type_tuple)
            if info is None or address is None:return None
            existing=stack_structs.get(address)
            if existing is not None and self.il._closed_type_key(existing['type'])==self.il._closed_type_key(type_tuple):
                return existing
            td_index=info['td'];type_def=self.il.meta.typedefs[td_index]
            type_fields=fields_for_type(td_index)
            initializer=[]
            for field_offset,field in sorted(type_fields.items()):
                absolute=type_def.field_start+next((i for i,off in enumerate(self.il.field_offsets[td_index] or ())
                    if off==field_offset),-1)
                if absolute<type_def.field_start or absolute>=type_def.field_start+type_def.field_count or \
                        absolute>=len(self.il.meta.fields):return None
                field_def=self.il.meta.fields[absolute]
                from il2cpp.csharp import field_attrs
                if (field_attrs(self.il,field_def)&7)!=6:return None
                field_type=field[7];field_name=field[0]
                field_enum=enum_underlying(field_type)
                field_name_type=self.il.type_name(field_type)
                field_letter=field_enum[0] if field_enum is not None else managed_type(field_type)
                if field_letter not in ('i','j','f','d','r'):return None
                field_width=(1 if field_letter=='r' else
                    {'bool':1,'System.Boolean':1,'byte':1,'System.Byte':1,'sbyte':1,
                     'System.SByte':1,'short':2,'System.Int16':2,'ushort':2,'System.UInt16':2,
                     'char':2,'System.Char':2}.get(field_name_type,8 if field_letter in ('j','d') else 4))
                physical_offset=field_offset-8
                field_address=address+physical_offset
                source=next(((start,slot) for start,slot in stack_slots.items()
                    if start<=field_address and field_address+field_width<=start+slot['width']),None)
                if source is None:return None
                slot_start,slot=source;delta=field_address-slot_start
                slot_value=slot.get('value')
                if slot_value is None:return None
                if field_width==4 and slot['width']==8 and delta in (0,4) and slot.get('lanes'):
                    value=slot['lanes'][delta//4]
                    if value is None:return None
                    if field_enum is not None:value='(%s)(%s)'%(field_name_type,value)
                    elif field_name_type in ('bool','System.Boolean') and value not in ('true','false'):
                        value='(%s != 0)'%value
                    initializer.append('%s = %s'%(field_name,value))
                    continue
                if slot['is_ref']:
                    if field_letter!='r' or delta!=0 or field_width>slot['width']:return None
                    value=slot_value
                elif field_letter=='r':
                    return None
                elif field_width==8 and slot['width']==8 and delta==0 and slot['cs_type'] in ('long','double'):
                    value=slot_value
                elif field_width==4 and slot['width']==4 and delta==0:
                    if field_letter=='f':
                        if slot['store_op']==0x38:value=slot_value
                        elif slot['store_op']==0x36:
                            value='global::System.BitConverter.ToSingle(global::System.BitConverter.GetBytes(%s), 0)'%slot_value
                        else:return None
                    elif field_letter=='i':
                        if slot['store_op']==0x36:value=slot_value
                        elif slot['store_op']==0x38:
                            value='global::System.BitConverter.ToInt32(global::System.BitConverter.GetBytes(%s), 0)'%slot_value
                        else:return None
                    else:return None
                elif field_width==4 and slot['width']==8 and delta in (0,4):
                    shift=delta*8
                    lane='unchecked((int)(%s >> %d))'%(slot_value,shift) if shift else 'unchecked((int)%s)'%slot_value
                    if field_letter=='f':
                        value='global::System.BitConverter.ToSingle(global::System.BitConverter.GetBytes(%s), 0)'%lane
                    elif field_letter=='i':value=lane
                    else:return None
                elif field_width==2 and slot['width']>=2 and delta==0:
                    value='(%s)(%s)'%({'j':'short'}.get(field_letter,'short'),slot_value)
                else:return None
                if field_enum is not None:value='(%s)(%s)'%(field_name_type,value)
                elif field_name_type in ('bool','System.Boolean') and value not in ('true','false'):
                    value='(%s != 0)'%value
                initializer.append('%s = %s'%(field_name,value))
            if not initializer:return None
            expression='new %s { %s }'%(self.il.type_name(type_tuple),', '.join(initializer))
            record={'expr':expression,'type':type_tuple,'td':td_index,'size':info['size'],'used':True}
            stack_structs[address]=record
            return record
        def captured_receiver(expr,declaring):
            if receiver_is_type(expr,declaring):return expr
            if expr!='this':return None
            matches=[]
            for field in fields_by_offset.values():
                if not field[3] or field[4] is None:continue
                candidate_expr=expr+'.'+field[0]
                reference_exprs.add(candidate_expr)
                reference_type_by_expr[candidate_expr]=field[4]
                reference_type_tuple_by_expr[candidate_expr]=field[7]
                if receiver_is_type(candidate_expr,declaring):matches.append(candidate_expr)
            return matches[0] if len(matches)==1 else None
        binary_ops = {
            0x46:('==',0x7f),0x47:('!=',0x7f),0x48:('<',0x7f),0x49:('<',0x7f),
            0x4a:('>',0x7f),0x4b:('>',0x7f),0x4c:('<=',0x7f),0x4d:('<=',0x7f),
            0x4e:('>=',0x7f),0x4f:('>=',0x7f),0x51:('==',0x7e),0x52:('!=',0x7e),
            0x53:('<',0x7e),0x54:('<',0x7e),0x55:('>',0x7e),0x56:('>',0x7e),
            0x57:('<=',0x7e),0x58:('<=',0x7e),0x59:('>=',0x7e),0x5a:('>=',0x7e),
            0x5b:('==',0x7d),0x5c:('!=',0x7d),0x5d:('<',0x7d),0x5e:('>',0x7d),
            0x5f:('<=',0x7d),0x60:('>=',0x7d),0x61:('==',0x7c),0x62:('!=',0x7c),
            0x63:('<',0x7c),0x64:('>',0x7c),0x65:('<=',0x7c),0x66:('>=',0x7c),
            0x6a:('+',0x7f),0x6b:('-',0x7f),0x6c:('*',0x7f),0x71:('&',0x7f),
            0x72:('|',0x7f),0x73:('^',0x7f),0x74:('<<',0x7f),0x75:('>>',0x7f),
            0x7c:('+',0x7e),0x7d:('-',0x7e),0x7e:('*',0x7e),0x83:('&',0x7e),
            0x84:('|',0x7e),0x85:('^',0x7e),0x86:('<<',0x7e),0x87:('>>',0x7e),
            0x92:('+',0x7d),0x93:('-',0x7d),0x94:('*',0x7d),0x95:('/',0x7d),
            0x96:('min',0x7d),0x97:('max',0x7d),0x98:('copysign',0x7d),
            0xa0:('+',0x7c),0xa1:('-',0x7c),0xa2:('*',0x7c),0xa3:('/',0x7c),
            0xa6:('min',0x7c),0xa7:('max',0x7c),0xa8:('copysign',0x7c),
        }
        try:
            while pos < end:
                at=pos
                op=data[pos]; pos+=1
                if op==0x41:
                    guard_end=self._metadata_init_guard_end(data,at,end)
                    if guard_end is not None:
                        pos=guard_end
                        continue
                if op == 0x01:
                    continue
                if op == 0x0b:
                    if control:
                        frame=control.pop()
                        result_type=frame.get('result_type')
                        if frame['kind']=='if' and not frame['else']:
                            if result_type is not None:return None
                            if frame.get('arm_terminated'):
                                restore_local_values(frame['entry_locals'])
                                current_stack_pointer=frame['sp_before']
                            elif current_stack_pointer != frame['sp_before']:return None
                            emit(frame['else_label'] + ': ;')
                        elif frame['kind']=='if' and frame['else']:
                            then_dead=frame.get('then_terminated',False)
                            else_dead=frame.get('arm_terminated',False)
                            if then_dead and else_dead:return None
                            if then_dead:
                                pass
                            elif else_dead:
                                restore_local_values(frame['then_locals'])
                                current_stack_pointer=frame['sp_then']
                            else:
                                if current_stack_pointer != frame['sp_then'] or                                         snapshot_local_values()!=frame['then_locals']:return None
                                current_stack_pointer = frame['sp_then']
                        elif current_stack_pointer != frame['sp_before']:
                            return None
                        if result_type is not None:
                            height=frame['height']
                            if len(stack)==height+1 and stack[-1][1]==result_type:
                                result_value=block_result_expression(stack[-1][0],result_type)
                                if result_value is None:return None
                                emit('%s = %s;'%(frame['result_name'],result_value))
                            elif len(stack)!=height or not frame.get('branched_to_end'):
                                return None
                        emit(frame['end'] + ': ;')
                        stack=stack[:frame['height']]
                        if result_type is not None:
                            stack.append((frame['result_name'],result_type))
                        continue
                    break
                if op in (0x02,0x03,0x04):
                    used_control_flow = True
                    block_type,pos=_sleb(data,pos,33,end)
                    block_result_type={-1:0x7f,-2:0x7e,-3:0x7d,-4:0x7c}.get(block_type)
                    if block_type!=-64 and block_result_type is None:return None
                    if op==0x03 and block_result_type is not None:return None
                    block_result_name=None
                    if block_result_type is not None:
                        label_index+=1
                        block_result_name='__wasmBlockResult%d'%label_index
                        extra_local_decls[block_result_name]=type_names[block_result_type]
                    if op==0x04:
                        if not stack:return None
                        condition,ctype=stack.pop()
                        if ctype!=0x7f:return None
                        else_label=new_label('else'); end_label=new_label('endif')
                        test=wasm_condition(condition)
                        emit('if (!(%s)) goto %s;'%(test,else_label))
                        control.append({'kind':'if','else':False,'else_label':else_label,
                                        'end':end_label,'height':len(stack),
                                        'sp_before':current_stack_pointer,'result_type':block_result_type,
                                        'result_name':block_result_name,'branched_to_end':False,
                                        'entry_locals':snapshot_local_values(),'then_locals':None,
                                        'then_terminated':False,'arm_terminated':False})
                    elif op==0x03:
                        head=new_label('loop');end_label=new_label('endloop')
                        emit(head + ': ;')
                        control.append({'kind':'loop','head':head,'end':end_label,
                                        'height':len(stack),
                                        'sp_before':current_stack_pointer,'result_type':None,
                                        'result_name':None,'branched_to_end':False})
                    else:
                        end_label=new_label('endblock')
                        control.append({'kind':'block','end':end_label,'height':len(stack),
                                        'sp_before':current_stack_pointer,'result_type':block_result_type,
                                        'result_name':block_result_name,'branched_to_end':False})
                elif op == 0x05:
                    if not control or control[-1]['kind']!='if' or control[-1]['else']:return None
                    frame=control[-1]
                    frame['sp_then']=current_stack_pointer
                    frame['then_locals']=snapshot_local_values()
                    frame['then_terminated']=frame.get('arm_terminated',False)
                    restore_local_values(frame['entry_locals'])
                    frame['arm_terminated']=False
                    current_stack_pointer=frame['sp_before']
                    if frame.get('result_type') is not None:
                        if len(stack)==frame['height']+1 and stack[-1][1]==frame['result_type']:
                            result_value=block_result_expression(stack[-1][0],frame['result_type'])
                            if result_value is None:return None
                            emit('%s = %s;'%(frame['result_name'],result_value))
                        elif len(stack)!=frame['height'] or not frame.get('branched_to_end'):
                            return None
                    elif len(stack)!=frame['height']:
                        return None
                    emit('goto %s;' % frame['end'])
                    emit(frame['else_label'] + ': ;')
                    frame['else']=True
                    frame['branched_to_end']=False
                    stack=stack[:frame['height']]
                elif op in (0x0c,0x0d):
                    depth,pos=_uleb(data,pos,end)
                    target=branch_target(depth)
                    if target is None:return None
                    target_frame=control[-1-depth] if depth<len(control) else None
                    target_result=(target_frame.get('result_type') if target_frame is not None else None)
                    if op==0x0d:
                        if not stack:return None
                        condition,ctype=stack.pop()
                        if ctype!=0x7f:return None
                        test=wasm_condition(condition)
                        if target=='__wasm_function_return':emit('if (%s) %s' % (test,function_return_statement))
                        elif target_result is not None:
                            if len(stack)!=target_frame['height']+1 or stack[-1][1]!=target_result:return None
                            result_value=block_result_expression(stack[-1][0],target_result)
                            if result_value is None:return None
                            emit('if (%s) { %s = %s; goto %s; }' %
                                 (test,target_frame['result_name'],result_value,target))
                        else:emit('if (%s) goto %s;'%(test,target))
                    elif target=='__wasm_function_return':
                        emit(function_return_statement);stack=[]
                    else:
                        if target_result is not None:
                            if len(stack)!=target_frame['height']+1 or stack[-1][1]!=target_result:return None
                            result_value=block_result_expression(stack[-1][0],target_result)
                            if result_value is None:return None
                            emit('%s = %s;'%(target_frame['result_name'],result_value))
                            target_frame['branched_to_end']=True
                        emit('goto %s;' % target)
                    if op==0x0c:
                        current_if_index=next((i for i in range(len(control)-1,-1,-1)
                            if control[i]['kind']=='if'),None)
                        target_index=(len(control)-1-depth if depth<len(control) else None)
                        if current_if_index is not None and (target_index is None or target_index<current_if_index):
                            control[current_if_index]['arm_terminated']=True
                    if target!='__wasm_function_return':
                        frame=control[-1-depth]
                        if target_result is None:stack=stack[:frame['height']]
                        elif op==0x0c:stack=stack[:frame['height']]
                elif op == 0x0e:
                    count,pos=_uleb(data,pos,end)
                    depths=[]
                    for _ in range(count+1):
                        depth,pos=_uleb(data,pos,end);depths.append(depth)
                    if not stack:return None
                    selector,stype=stack.pop()
                    if stype!=0x7f:return None
                    labels=[branch_target(depth) for depth in depths]
                    if any(label is None for label in labels):return None
                    if any(depth<len(control) and control[-1-depth].get('result_type') is not None
                           for depth in depths):return None
                    emit('switch (%s) {' % selector)
                    for case,label in enumerate(labels[:-1]):
                        emit('case %d: %s'%(case,function_return_statement if label=='__wasm_function_return' else 'goto %s;'%label))
                    emit('default: %s' % (function_return_statement if labels[-1]=='__wasm_function_return' else 'goto %s;'%labels[-1]))
                    emit('}')
                    depth=depths[-1]
                    stack=[] if depth==len(control) else stack[:control[-1-depth]['height']]
                elif op == 0x41:
                    value,pos=_sleb(data,pos,32,end); stack.append((str(value),0x7f))
                elif op == 0x42:
                    value,pos=_sleb(data,pos,64,end); stack.append((str(value)+'L',0x7e))
                elif op == 0x43:
                    value=struct.unpack_from('<f',data,pos)[0];pos+=4;stack.append((repr(value)+'f',0x7d))
                elif op == 0x44:
                    value=struct.unpack_from('<d',data,pos)[0];pos+=8;stack.append((repr(value)+'d',0x7c))
                elif op in (0x23,0x24):
                    index,pos=_uleb(data,pos,end)
                    if index!=0 or not stack_pointer_supported:return None
                    if op==0x23:
                        stack.append((stack_address(current_stack_pointer),0x7f))
                    else:
                        if not stack:return None
                        value,typ=stack.pop()
                        if typ!=0x7f or value not in stack_address_by_expr:return None
                        current_stack_pointer=stack_address_by_expr[value]
                elif op == 0x20:
                    index,pos=_uleb(data,pos,end)
                    if index not in local_exprs: return None
                    stack.append(local_symbolic_values.get(index,local_exprs[index]))
                elif op in (0x21,0x22):
                    index,pos=_uleb(data,pos,end)
                    if index not in local_exprs or not stack: return None
                    value=stack.pop()
                    target,typ=local_exprs[index]
                    if typ != value[1]: return None
                    assigned=value[0]
                    if (assigned in managed_struct_pointer_by_expr or assigned in managed_byref_pointer_by_expr or
                            assigned in stack_struct_chunks or assigned in wasm_array_element_ptr_by_expr or
                            assigned in wasm_managed_pointer_by_expr or
                            assigned in wasm_array_scaled_index_by_expr):
                        local_symbolic_values[index]=(assigned,typ)
                        if op==0x22:stack.append((assigned,typ))
                        continue
                    if assigned in wasm_class_ptr_by_expr:
                        local_symbolic_values[index]=(assigned,typ)
                        if op==0x22:stack.append((assigned,typ))
                        continue
                    if assigned in pending_virtual_values:
                        local_symbolic_values[index]=(assigned,typ)
                        if op==0x22:stack.append((assigned,typ))
                        continue
                    if (assigned in wasm_typeinfo_by_expr or assigned in wasm_static_base_by_expr or
                            assigned in usage_expr_by_expr):
                        local_symbolic_values[index]=(assigned,typ)
                        if op==0x22:stack.append((assigned,typ))
                        continue
                    local_symbolic_values.pop(index,None)
                    if assigned in stack_address_by_expr:
                        stack_address_by_expr[target]=stack_address_by_expr[assigned]
                        stack_pointer_locals.add(target)
                        reference_exprs.discard(target)
                        reference_type_by_expr.pop(target,None)
                        reference_type_tuple_by_expr.pop(target,None)
                        if op==0x22:stack.append((target,typ))
                        continue
                    if target in stack_pointer_locals:
                        stack_pointer_locals.discard(target)
                        stack_address_by_expr.pop(target,None)
                    current_expr=local_symbolic_values.get(index,local_exprs[index])[0]
                    assigned_ref=assigned in reference_exprs
                    null_ref=(assigned=='0' and
                              (current_expr in reference_exprs or current_expr in reference_type_tuple_by_expr))
                    assigned_type_tuple=(reference_type_tuple_by_expr.get(assigned)
                                         if assigned_ref else None)
                    if assigned_ref:
                        assigned_cs_type=(self.il.type_name(assigned_type_tuple)
                                          if assigned_type_tuple else 'object')
                    elif null_ref:
                        assigned_type_tuple=reference_type_tuple_by_expr.get(current_expr)
                        assigned_cs_type=(self.il.type_name(assigned_type_tuple)
                                          if assigned_type_tuple else local_cs_types.get(index,'object'))
                        assigned='null'
                    elif assigned in bool_exprs:
                        assigned_cs_type='bool'
                    else:
                        assigned_cs_type=type_names.get(typ,'int')
                    aliases=local_aliases_by_type.setdefault(index,{})
                    alias=aliases.get(assigned_cs_type)
                    if alias is None:
                        parameter_type=local_parameter_types.get(index)
                        if target=='this':
                            if index not in reused_param_locals:
                                alias='__wasmParamLocal%d'%index
                                reused_param_locals[index]=alias
                                local_cs_types[index]=assigned_cs_type
                            else:
                                alias='__wasmParamLocal%d_wasm%d'%(index,len(aliases))
                                extra_local_decls[alias]=assigned_cs_type
                        elif parameter_type is not None:
                            if assigned_cs_type==parameter_type:
                                alias=target
                            else:
                                alias='%s_wasm%d'%(target,len(aliases))
                                extra_local_decls[alias]=assigned_cs_type
                        elif index not in local_cs_types:
                            alias=target
                            local_cs_types[index]=assigned_cs_type
                        elif local_cs_types[index]==assigned_cs_type:
                            alias=target
                        else:
                            alias='%s_wasm%d'%(target,len(aliases))
                            extra_local_decls[alias]=assigned_cs_type
                        aliases[assigned_cs_type]=alias
                    if assigned_ref or null_ref:
                        reference_exprs.add(alias)
                        if assigned_ref and assigned in reference_type_by_expr:
                            reference_type_by_expr[alias]=reference_type_by_expr[assigned]
                        elif assigned_type_tuple is not None:
                            type_td=self.il.td_of_ty(assigned_type_tuple)
                            if type_td is not None:reference_type_by_expr[alias]=type_td
                        if assigned_type_tuple is not None:
                            reference_type_tuple_by_expr[alias]=assigned_type_tuple
                    else:
                        reference_exprs.discard(alias)
                        reference_type_by_expr.pop(alias,None)
                        reference_type_tuple_by_expr.pop(alias,None)
                        if assigned in bool_exprs:bool_exprs.add(alias)
                    if assigned in allocated_exprs or assigned in allocated_locals:
                        allocated_locals.add(alias)
                    else:
                        allocated_locals.discard(alias)
                    local_symbolic_values[index]=(alias,typ)
                    emit('%s = %s;'%(alias,assigned))
                    if op==0x22:stack.append((alias,typ))
                    continue
                elif op in (0x28,0x29,0x2a,0x2b,0x2c,0x2d,0x2e,0x2f,
                            0x30,0x31,0x32,0x33,0x34,0x35):
                    align,pos=_uleb(data,pos,end); offset,pos=_uleb(data,pos,end)
                    if not stack:return None
                    address,atype=stack.pop()
                    load_type=slot_type(op)
                    managed_pointer=wasm_managed_pointer_by_expr.get(address)
                    if managed_pointer is not None:
                        address,member_offset=managed_pointer
                        offset+=member_offset
                    if atype==0x7f and address in stack_address_by_expr:
                        slot_address=stack_address_by_expr[address]+offset
                        width=memory_width(op)
                        struct_match=next(((base,record) for base,record in stack_structs.items()
                            if width is not None and base<=slot_address and
                               slot_address+width<=base+record['size']),None)
                        if struct_match is not None:
                            struct_base,record=struct_match
                            relative=slot_address-struct_base
                            struct_fields=fields_for_type(record['td'])
                            field=struct_fields.get(relative+8)
                            if field is not None and field[2]==load_type and field[5]==op:
                                expr=record['expr']+'.'+field[0]
                                record['used']=True
                                if field[3]:
                                    reference_exprs.add(expr)
                                    if field[4] is not None:reference_type_by_expr[expr]=field[4]
                                    reference_type_tuple_by_expr[expr]=field[7]
                                if field[1] in ('bool','System.Boolean'):bool_exprs.add(expr)
                                if enum_underlying(field[7]) is not None:enum_type_by_expr[expr]=field[7]
                                stack.append((expr,load_type))
                                continue
                            if width is None or width>8:return None
                            struct_chunk_index+=1
                            expr='__wasmStructChunk%d'%struct_chunk_index
                            stack_struct_chunks[expr]=(record,relative,width)
                            stack.append((expr,load_type))
                            continue
                        slot=stack_slots.get(slot_address)
                        reinterpret_load={0x38:(0x28,0x7f,'ToInt32'),
                                          0x39:(0x29,0x7e,'ToInt64'),
                                          0x36:(0x2a,0x7d,'ToSingle'),
                                          0x37:(0x2b,0x7c,'ToDouble')}
                        bitcast=reinterpret_load.get(slot['store_op']) if slot is not None else None
                        is_bitcast=(bitcast is not None and op==bitcast[0] and load_type==bitcast[1])
                        if op==0x29 and load_type==0x7e and slot is not None:
                            low_slot=slot;high_slot=stack_slots.get(slot_address+4)
                            if low_slot['width']==4 and high_slot is not None and high_slot['width']==4:
                                def lane_bits(lane):
                                    lane_expr=lane['name']
                                    if lane['store_op']==0x38:
                                        return '((ulong)(uint)global::System.BitConverter.ToInt32(global::System.BitConverter.GetBytes(%s), 0))'%lane_expr
                                    if lane['store_op'] in (0x36,0x3a,0x3b):
                                        return '((ulong)(uint)(%s))'%lane_expr
                                    return None
                                low_bits=lane_bits(low_slot);high_bits=lane_bits(high_slot)
                                if low_bits is not None and high_bits is not None:
                                    expr='unchecked((long)(%s | (%s << 32)))'%(low_bits,high_bits)
                                    stack_lane_values[expr]=(low_slot.get('value'),high_slot.get('value'))
                                    stack.append((expr,0x7e))
                                    continue
                        if slot is None and width is not None and any(
                                start<=slot_address and slot_address+width<=stop
                                for start,stop in zeroed_stack_ranges):
                            zero_value={0x7f:'0',0x7e:'0L',0x7d:'0.0f',0x7c:'0.0d'}.get(load_type)
                            if zero_value is None:return None
                            stack.append((zero_value,load_type));continue
                        if slot is None or (not is_bitcast and
                                (op not in slot_loads(slot['store_op']) or slot['wasm_type']!=load_type)):
                            return None
                        if slot.get('value')=='0':
                            stack.append(('0',load_type));continue
                        expr=slot['name']
                        if is_bitcast:
                            if bitcast[2] in ('ToInt32','ToInt64'):
                                expr='global::System.BitConverter.%s(global::System.BitConverter.GetBytes(%s), 0)'%(bitcast[2],expr)
                            else:
                                expr='global::System.BitConverter.%s(global::System.BitConverter.GetBytes(%s), 0)'%(bitcast[2],expr)
                        if slot['is_ref']:
                            reference_exprs.add(expr)
                            if slot['type_index'] is not None:
                                reference_type_by_expr[expr]=slot['type_index']
                            reference_type_tuple_by_expr[expr]=slot['type_tuple']
                        stack.append((expr,load_type))
                        continue
                    if op==0x28 and offset==0 and address in wasm_string_slot_by_expr:
                        expression=wasm_string_slot_by_expr[address]
                        reference_exprs.add(expression)
                        string_td=self._system_types.get('String')
                        if string_td is not None:reference_type_by_expr[expression]=string_td
                        stack.append((expression,load_type));continue
                    constant_address=literal_int(address)
                    if op==0x28 and offset==0 and constant_address is not None:
                        usage=self.il.decode_slot(constant_address)
                        if usage is not None:
                            kind=usage.get('kind')
                            if kind==5 and usage.get('text') is not None:
                                expr=usage['text']
                                reference_exprs.add(expr)
                                string_td=self._system_types.get('String')
                                if string_td is not None:reference_type_by_expr[expr]=string_td
                            else:
                                expr='__wasm_usage_%d'%constant_address
                                usage_expr_by_expr[expr]=usage
                                if kind==1 and usage.get('td') is not None:
                                    wasm_typeinfo_by_expr[expr]=usage['td']
                            stack.append((expr,load_type))
                            continue
                    if address in wasm_typeinfo_by_expr and offset==92 and atype==0x7f and op==0x28:
                        static_type=wasm_typeinfo_by_expr[address]
                        static_expr='__wasm_static_fields_%d'%static_type
                        wasm_static_base_by_expr[static_expr]=static_type
                        stack.append((static_expr,load_type))
                        continue
                    if address in wasm_static_base_by_expr and atype==0x7f:
                        static_type=wasm_static_base_by_expr[address]
                        static_fields=self.il.static_off_names(static_type) or {}
                        entry=static_fields.get(offset)
                        if entry is None:return None
                        field_name,field_type_index=entry
                        field_type=(self.il.types[field_type_index]
                                    if 0<=field_type_index<len(self.il.types) else None)
                        field_name=safe_ident(sanitize(field_name))
                        field_expr=self.il.type_name((static_type,0x12 << 16))+'.'+field_name
                        field_type_name=self.il.type_name(field_type) if field_type else ''
                        enum_info=enum_underlying(field_type)
                        scalar_name=enum_info[1] if enum_info is not None else field_type_name
                        field_letter=simple.get(scalar_name)
                        field_info=reference_type_info(field_type)
                        is_ref=field_letter is None and field_info is not None
                        field_wasm=0x7f if is_ref else ({'i':0x7f,'j':0x7e,'f':0x7d,'d':0x7c}.get(field_letter))
                        narrow={'bool':0x2d,'System.Boolean':0x2d,'byte':0x2d,'System.Byte':0x2d,
                            'sbyte':0x2c,'System.SByte':0x2c,'short':0x2e,'System.Int16':0x2e,
                            'ushort':0x2f,'System.UInt16':0x2f,'char':0x2f,'System.Char':0x2f}
                        expected_op=narrow.get(scalar_name,({0x7f:0x28,0x7e:0x29,0x7d:0x2a,0x7c:0x2b}.get(field_wasm)))
                        if field_wasm!=load_type or op!=expected_op:return None
                        if is_ref:
                            reference_exprs.add(field_expr)
                            if field_info[1] is not None:reference_type_by_expr[field_expr]=field_info[1]
                            reference_type_tuple_by_expr[field_expr]=field_type
                        if scalar_name in ('bool','System.Boolean'):bool_exprs.add(field_expr)
                        if enum_info is not None:enum_type_by_expr[field_expr]=field_type
                        stack.append((field_expr,load_type))
                        continue
                    array_pointer=wasm_array_element_ptr_by_expr.get(address)
                    if array_pointer is not None and atype==0x7f:
                        array_expr,index_expr,element_type,element_size,pointer_offset=array_pointer
                        data_offset=pointer_offset+offset-16
                        if data_offset<0:return None
                        element_delta,relative=divmod(data_offset,element_size)
                        if element_delta:
                            element_index='(%s + %d)'%(index_expr,element_delta)
                        else:element_index=index_expr
                        element_expr='%s[%s]'%(array_expr,element_index)
                        width=memory_width(op)
                        if width is None or relative+width>element_size:return None
                        element_info=value_type_info(element_type)
                        if element_info is None:
                            element_name=self.il.type_name(element_type) if element_type else ''
                            element_kind=managed_type(element_type)
                            expected_load={'bool':0x2d,'System.Boolean':0x2d,
                                'byte':0x2d,'System.Byte':0x2d,'sbyte':0x2c,'System.SByte':0x2c,
                                'short':0x2e,'System.Int16':0x2e,'ushort':0x2f,
                                'System.UInt16':0x2f,'char':0x2f,'System.Char':0x2f,
                                'long':0x29,'System.Int64':0x29,'ulong':0x29,
                                'System.UInt64':0x29,'float':0x2a,'System.Single':0x2a,
                                'double':0x2b,'System.Double':0x2b}.get(element_name,
                                0x28 if element_kind in ('i','r') else None)
                            if (relative!=0 or element_kind is None or expected_load!=op or
                                    load_type!=wasm_valtype(element_kind)):return None
                            if element_kind=='r':
                                element_info_ref=reference_type_info(element_type)
                                reference_exprs.add(element_expr)
                                if element_info_ref is not None and element_info_ref[1] is not None:
                                    reference_type_by_expr[element_expr]=element_info_ref[1]
                                reference_type_tuple_by_expr[element_expr]=element_type
                            if element_name in ('bool','System.Boolean'):bool_exprs.add(element_expr)
                            if enum_underlying(element_type) is not None:
                                enum_type_by_expr[element_expr]=element_type
                            stack.append((element_expr,load_type));continue
                        field=struct_field_at(element_type,relative)
                        if field is not None and field[2]==load_type and field[5]==op:
                            field_expr=element_expr+'.'+field[0]
                            if field[3]:
                                reference_exprs.add(field_expr)
                                if field[4] is not None:reference_type_by_expr[field_expr]=field[4]
                                reference_type_tuple_by_expr[field_expr]=field[7]
                            if field[1] in ('bool','System.Boolean'):bool_exprs.add(field_expr)
                            if enum_underlying(field[7]) is not None:enum_type_by_expr[field_expr]=field[7]
                            stack.append((field_expr,load_type));continue
                        if width>8:return None
                        record_key=(array_expr,element_index)
                        record=array_struct_records.get(record_key)
                        if record is None:
                            record={'expr':element_expr,'type':element_type,
                                    'td':value_type_info(element_type)['td'],
                                    'size':element_size,'used':False}
                            array_struct_records[record_key]=record
                        struct_chunk_index+=1
                        chunk_expr='__wasmArrayStructChunk%d'%struct_chunk_index
                        stack_struct_chunks[chunk_expr]=(record,relative,width)
                        stack.append((chunk_expr,load_type));continue
                    array_tuple=reference_type_tuple_by_expr.get(address)
                    if array_tuple is not None and self.il._type_enum(array_tuple)==0x1d and atype==0x7f:
                        if offset==12 and op==0x28:
                            expression=address+'.Length'
                            stack.append((expression,load_type))
                            continue
                        if offset>=16:
                            element_type=self.il.type_from_ptr(array_tuple[0])
                            element_name=self.il.type_name(element_type) if element_type else ''
                            element_kind=managed_type(element_type)
                            element_struct=value_type_info(element_type)
                            element_size=element_struct['size'] if element_struct is not None else {
                                'bool':1,'System.Boolean':1,'byte':1,'System.Byte':1,
                                'sbyte':1,'System.SByte':1,'short':2,'System.Int16':2,
                                'ushort':2,'System.UInt16':2,'char':2,'System.Char':2,
                                'long':8,'System.Int64':8,'ulong':8,'System.UInt64':8,
                                'double':8,'System.Double':8}.get(element_name,
                                4 if element_kind in ('i','r','f') else None)
                            element_data_offset=offset-16
                            if element_struct is not None and element_size and element_data_offset>=0:
                                element_index,relative=divmod(element_data_offset,element_size)
                                width=memory_width(op)
                                if width is None or relative+width>element_size:return None
                                expression='%s[%d]'%(address,element_index)
                                record_key=(address,element_index)
                                record=array_struct_records.get(record_key)
                                if record is None:
                                    record={'expr':expression,'type':element_type,
                                            'td':element_struct['td'],'size':element_size,'used':False}
                                    array_struct_records[record_key]=record
                                field=struct_field_at(element_type,relative)
                                if field is not None and field[2]==load_type and field[5]==op:
                                    field_expr=expression+'.'+field[0]
                                    if field[3]:
                                        reference_exprs.add(field_expr)
                                        if field[4] is not None:reference_type_by_expr[field_expr]=field[4]
                                        reference_type_tuple_by_expr[field_expr]=field[7]
                                    if field[1] in ('bool','System.Boolean'):bool_exprs.add(field_expr)
                                    if enum_underlying(field[7]) is not None:enum_type_by_expr[field_expr]=field[7]
                                    stack.append((field_expr,load_type));continue
                                if width>8:return None
                                struct_chunk_index+=1
                                chunk_expr='__wasmArrayStructChunk%d'%struct_chunk_index
                                stack_struct_chunks[chunk_expr]=(record,relative,width)
                                stack.append((chunk_expr,load_type));continue
                            expected_load={'bool':0x2d,'System.Boolean':0x2d,'byte':0x2d,'System.Byte':0x2d,
                                'sbyte':0x2c,'System.SByte':0x2c,'short':0x2e,'System.Int16':0x2e,
                                'ushort':0x2f,'System.UInt16':0x2f,'char':0x2f,'System.Char':0x2f,
                                'long':0x29,'System.Int64':0x29,'ulong':0x29,'System.UInt64':0x29,
                                'float':0x2a,'System.Single':0x2a,'double':0x2b,'System.Double':0x2b}.get(element_name,
                                0x28 if element_kind in ('i','r') else None)
                            if element_size and expected_load==op and (offset-16)%element_size==0 and element_kind is not None and load_type==wasm_valtype(element_kind):
                                expression='%s[%d]'%(address,(offset-16)//element_size)
                                if element_kind=='r':
                                    reference_exprs.add(expression)
                                    element_info=reference_type_info(element_type)
                                    if element_info is not None and element_info[1] is not None:
                                        reference_type_by_expr[expression]=element_info[1]
                                    reference_type_tuple_by_expr[expression]=element_type
                                if element_name in ('bool','System.Boolean'):bool_exprs.add(expression)
                                stack.append((expression,load_type))
                                continue
                    if address in wasm_class_ptr_by_expr and atype==0x7f and op==0x28:
                        receiver_expr,class_offset=wasm_class_ptr_by_expr[address]
                        absolute_offset=class_offset+offset
                        value_expr='__wasm_vtable_%s_%d'%(receiver_expr,absolute_offset)
                        # The 32-bit Il2CppClass vtable begins at byte 188;
                        # each VirtualInvokeData row is {method, methodPtr}.
                        # Both words at base+slot*8 identify the same slot.
                        delta=absolute_offset-188
                        if delta>=0 and delta%8 in (0,4):
                            vtable_slot_by_expr[value_expr]=delta//8
                        stack.append((value_expr,load_type))
                        continue
                    if address in managed_byref_pointer_by_expr and atype==0x7f:
                        owner_type,owner_expr=managed_byref_pointer_by_expr[address]
                        if offset!=0:return None
                        owner_name=self.il.type_name(owner_type)
                        enum_info=enum_underlying(owner_type)
                        scalar_name=enum_info[1] if enum_info is not None else owner_name
                        owner_letter=managed_type(owner_type)
                        owner_info=reference_type_info(owner_type)
                        is_ref=owner_letter=='r'
                        expected_wasm=0x7f if is_ref else wasm_valtype(owner_letter)
                        narrow={'bool':0x2d,'System.Boolean':0x2d,'byte':0x2d,'System.Byte':0x2d,
                            'sbyte':0x2c,'System.SByte':0x2c,'short':0x2e,'System.Int16':0x2e,
                            'ushort':0x2f,'System.UInt16':0x2f,'char':0x2f,'System.Char':0x2f}
                        expected_op=narrow.get(scalar_name,({0x7f:0x28,0x7e:0x29,0x7d:0x2a,0x7c:0x2b}.get(expected_wasm)))
                        if expected_wasm!=load_type or expected_op!=op:return None
                        if is_ref:
                            reference_exprs.add(owner_expr)
                            if owner_info is not None and owner_info[1] is not None:
                                reference_type_by_expr[owner_expr]=owner_info[1]
                            reference_type_tuple_by_expr[owner_expr]=owner_type
                        if scalar_name in ('bool','System.Boolean'):bool_exprs.add(owner_expr)
                        if enum_info is not None:enum_type_by_expr[owner_expr]=owner_type
                        stack.append((owner_expr,load_type));continue
                    if address in managed_struct_pointer_by_expr and atype==0x7f:
                        owner_type,owner_expr,base_offset,_=managed_struct_pointer_by_expr[address]
                        field=struct_field_at(owner_type,base_offset+offset)
                        if field is None or field[2]!=load_type or field[5]!=op:
                            info=value_type_info(owner_type)
                            if (op==0x29 and load_type==0x7e and base_offset==0 and
                                    offset%8==0 and info is not None and offset+8<=info['size']):
                                struct_chunk_index+=1
                                chunk_expr='__wasm_struct_chunk_%d'%struct_chunk_index
                                record_key=(owner_type,owner_expr,base_offset)
                                record=managed_struct_chunk_records.get(record_key)
                                if record is None:
                                    record={'expr':owner_expr,'type':owner_type,'td':info['td'],
                                            'size':info['size'],'used':False}
                                    managed_struct_chunk_records[record_key]=record
                                stack_struct_chunks[chunk_expr]=(record,offset,8)
                                stack.append((chunk_expr,load_type));continue
                            return None
                        expression=owner_expr+'.'+field[0]
                        if field[3]:
                            reference_exprs.add(expression)
                            if field[4] is not None:reference_type_by_expr[expression]=field[4]
                            reference_type_tuple_by_expr[expression]=field[7]
                        if field[1] in ('bool','System.Boolean'):bool_exprs.add(expression)
                        if enum_underlying(field[7]) is not None:enum_type_by_expr[expression]=field[7]
                        stack.append((expression,load_type));continue
                    base_type=reference_type_by_expr.get(address)
                    active_fields=fields_for_type(base_type) if base_type is not None else None
                    field=(active_fields or {}).get(offset)
                    nested_value_field=value_field_covering(base_type,offset) if field is None and base_type is not None else None
                    if (nested_value_field is not None and atype==0x7f):
                        nested=struct_field_at(nested_value_field[1],offset-nested_value_field[3])
                        if nested is not None and nested[2]==load_type and nested[5]==op:
                            expression=address+'.'+nested_value_field[0]+'.'+nested[0]
                            if nested[3]:
                                reference_exprs.add(expression)
                                if nested[4] is not None:reference_type_by_expr[expression]=nested[4]
                                reference_type_tuple_by_expr[expression]=nested[7]
                            if nested[1] in ('bool','System.Boolean'):bool_exprs.add(expression)
                            if enum_underlying(nested[7]) is not None:enum_type_by_expr[expression]=nested[7]
                            stack.append((expression,load_type));continue
                        relative=offset-nested_value_field[3];nested_info=nested_value_field[2]
                        if (op==0x29 and load_type==0x7e and relative%8==0 and
                                0<=relative and relative+8<=nested_info['size']):
                            struct_chunk_index+=1;chunk_expr='__wasm_struct_chunk_%d'%struct_chunk_index
                            owner_expr=address+'.'+nested_value_field[0]
                            record_key=(nested_value_field[1],owner_expr,0)
                            record=managed_struct_chunk_records.get(record_key)
                            if record is None:
                                record={'expr':owner_expr,'type':nested_value_field[1],
                                        'td':nested_info['td'],'size':nested_info['size'],'used':False}
                                managed_struct_chunk_records[record_key]=record
                            stack_struct_chunks[chunk_expr]=(record,relative,8)
                            stack.append((chunk_expr,load_type));continue
                    if field is None and base_type is not None and atype==0x7f:
                        property_info=direct_property_at(base_type,offset,op,load_type)
                        if property_info is not None and property_info[1] is not None:
                            expression=address+'.'+property_info[0];property_type=property_info[1]
                            property_kind=managed_type(property_type)
                            if property_kind=='r':
                                reference_exprs.add(expression)
                                property_ref=reference_type_info(property_type)
                                if property_ref is not None and property_ref[1] is not None:
                                    reference_type_by_expr[expression]=property_ref[1]
                                reference_type_tuple_by_expr[expression]=property_type
                            if self.il.type_name(property_type) in ('bool','System.Boolean'):bool_exprs.add(expression)
                            if enum_underlying(property_type) is not None:enum_type_by_expr[expression]=property_type
                            stack.append((expression,load_type));continue
                    if field is None and offset==0 and address in reference_type_by_expr and atype==0x7f and op==0x28:
                        class_expr='__wasm_class_%s'%address
                        wasm_class_ptr_by_expr[class_expr]=(address,0)
                        stack.append((class_expr,load_type))
                        continue
                    usage_pointer=usage_expr_by_expr.get(address)
                    if (usage_pointer is not None and usage_pointer.get('kind')==6 and
                            atype==0x7f and op==0x28 and load_type==0x7f):
                        usage_index=usage_pointer.get('idx')
                        usage_field='__wasm_method_usage_%s_%d'%(usage_index,offset)
                        usage_expr_by_expr[usage_field]=usage_pointer
                        stack.append((usage_field,load_type));continue
                    delegate_tuple=reference_type_tuple_by_expr.get(address)
                    if (field is None and atype==0x7f and op==0x28 and offset in (12,20,32) and
                            is_delegate_type(delegate_tuple)):
                        delegate_field_index+=1
                        delegate_field='__wasm_delegate_field_%d'%delegate_field_index
                        delegate_field_by_expr[delegate_field]=(address,offset,delegate_tuple)
                        stack.append((delegate_field,load_type))
                        continue
                    if base_type is None or atype!=0x7f or not field or field[2]!=load_type or field[5]!=op:return None
                    expr=address + '.' + field[0]
                    if field[3]:
                        reference_exprs.add(expr)
                        if field[4] is not None:reference_type_by_expr[expr]=field[4]
                        reference_type_tuple_by_expr[expr]=field[7]
                    if field[1] in ('bool','System.Boolean'): bool_exprs.add(expr)
                    if enum_underlying(field[7]) is not None:enum_type_by_expr[expr]=field[7]
                    stack.append((expr,load_type))
                elif op in (0x36,0x37,0x38,0x39,0x3a,0x3b,0x3c,0x3d,0x3e):
                    align,pos=_uleb(data,pos,end); offset,pos=_uleb(data,pos,end)
                    if len(stack)<2:return None
                    value,vtype=stack.pop(); address,atype=stack.pop()
                    managed_pointer=wasm_managed_pointer_by_expr.get(address)
                    if managed_pointer is not None:
                        address,member_offset=managed_pointer
                        offset+=member_offset
                    if value in stack_struct_chunks and atype==0x7f:
                        source_record,relative,chunk_width=stack_struct_chunks[value]
                        width=memory_width(op)
                        base_type=reference_type_by_expr.get(address)
                        destination_offset=offset-relative
                        value_field=value_field_at(base_type,destination_offset)
                        if (width==chunk_width and value_field is not None and
                                self.il._closed_type_key(value_field[1])==
                                self.il._closed_type_key(source_record['type']) and
                                source_record['size']==value_field[2]['size'] and
                                0<=relative and relative+width<=source_record['size']):
                            copy_key=(address,destination_offset)
                            copied=managed_field_struct_copies.get(copy_key)
                            if copied is None or copied['record'] is not source_record:
                                copied={'record':source_record,'segments':[],'field':value_field[0]}
                                managed_field_struct_copies[copy_key]=copied
                            copied['segments'].append((relative,width))
                            covered=[]
                            for start,length in sorted(copied['segments']):
                                stop=start+length
                                if covered and start<=covered[-1][1]:
                                    covered[-1]=(covered[-1][0],max(covered[-1][1],stop))
                                else:covered.append((start,stop))
                            if len(covered)==1 and covered[0]==(0,source_record['size']):
                                emit('%s.%s = %s;'%(address,copied['field'],source_record['expr']))
                                source_record['used']=True
                                del managed_field_struct_copies[copy_key]
                            continue
                    if (atype==0x7f and address in managed_struct_pointer_by_expr and
                            not (address in stack_address_by_expr and value in stack_struct_chunks)):
                        owner_type,owner_expr,base_offset,_=managed_struct_pointer_by_expr[address]
                        if not emit_sret_store(owner_type,owner_expr,base_offset+offset,op,value,vtype):return None
                        continue
                    if (atype==0x7f and address in managed_byref_pointer_by_expr and
                            not (address in stack_address_by_expr and value in stack_struct_chunks)):
                        owner_type,owner_expr=managed_byref_pointer_by_expr[address]
                        if offset!=0:return None
                        owner_name=self.il.type_name(owner_type)
                        enum_info=enum_underlying(owner_type)
                        scalar_name=enum_info[1] if enum_info is not None else owner_name
                        owner_letter=managed_type(owner_type)
                        owner_info=reference_type_info(owner_type)
                        store_type={0x36:0x7f,0x37:0x7e,0x38:0x7d,0x39:0x7c,
                                    0x3a:0x7f,0x3b:0x7f,0x3c:0x7e,0x3d:0x7e,0x3e:0x7e}.get(op)
                        narrow_store={'bool':0x3a,'System.Boolean':0x3a,'byte':0x3a,'System.Byte':0x3a,
                            'sbyte':0x3a,'System.SByte':0x3a,'short':0x3b,'System.Int16':0x3b,
                            'ushort':0x3b,'System.UInt16':0x3b,'char':0x3b,'System.Char':0x3b}
                        expected_store=narrow_store.get(scalar_name,({'i':0x36,'j':0x37,'f':0x38,'d':0x39}.get(owner_letter)))
                        if store_type is None or vtype!=store_type or expected_store!=op:return None
                        if owner_letter=='r':
                            if value=='0':value='null'
                            elif value not in reference_exprs or not expression_assignable_to(value,owner_type):return None
                        elif scalar_name in ('bool','System.Boolean'):
                            if value not in bool_exprs and value not in ('true','false'):value='(%s != 0)'%value
                        elif enum_info is not None:
                            value='(%s)(%s)'%(owner_name,value)
                        elif scalar_name in ('byte','System.Byte','sbyte','System.SByte','short','System.Int16','ushort','System.UInt16','char','System.Char'):
                            cast={'System.Byte':'byte','System.SByte':'sbyte','System.Int16':'short','System.UInt16':'ushort','System.Char':'char'}.get(scalar_name,scalar_name)
                            value='(%s)(%s)'%(cast,value)
                        emit('%s = %s;'%(owner_expr,value));continue
                    if atype==0x7f and address in stack_address_by_expr:
                        slot_address=stack_address_by_expr[address]+offset
                        width=memory_width(op)
                        if value in stack_struct_chunks:
                            source_record,relative,chunk_width=stack_struct_chunks[value]
                            if width>chunk_width or relative+width>source_record['size']:
                                return None
                            destination_base=slot_address-relative
                            copied=stack_struct_copies.get(destination_base)
                            if copied is None:
                                copied={'record':source_record,'segments':[]}
                                stack_struct_copies[destination_base]=copied
                            else:
                                covered_before=[]
                                for start,length in sorted(copied['segments']):
                                    stop=start+length
                                    if covered_before and start<=covered_before[-1][1]:
                                        covered_before[-1]=(covered_before[-1][0],
                                                            max(covered_before[-1][1],stop))
                                    else:covered_before.append((start,stop))
                                is_complete=(len(covered_before)==1 and
                                             covered_before[0]==(0,copied['record']['size']))
                                if copied['record'] is not source_record or is_complete:
                                    copied={'record':source_record,'segments':[]}
                                    stack_struct_copies[destination_base]=copied
                            copied['segments'].append((relative,width))
                            covered=[]
                            for start,length in sorted(copied['segments']):
                                stop=start+length
                                if covered and start<=covered[-1][1]:
                                    covered[-1]=(covered[-1][0],max(covered[-1][1],stop))
                                else:covered.append((start,stop))
                            if len(covered)==1 and covered[0]==(0,source_record['size']):
                                stack_structs[destination_base]=source_record
                            continue
                        if width is None or value in stack_address_by_expr:
                            return None
                        is_ref=value in reference_exprs
                        if is_ref:
                            type_tuple=reference_type_tuple_by_expr.get(value)
                            cs_type=self.il.type_name(type_tuple) if type_tuple else 'object'
                            type_info=reference_type_info(type_tuple) if type_tuple else None
                            type_index=type_info[1] if type_info is not None else None
                        elif value in bool_exprs:
                            cs_type='int'
                            value='(%s ? 1 : 0)'%value
                            is_ref=False;type_tuple=None;type_index=None
                        elif value in enum_type_by_expr:
                            enum_info=enum_underlying(enum_type_by_expr[value])
                            if enum_info is None or enum_info[0]!=({0x7f:'i',0x7e:'j'}.get(vtype)):return None
                            cs_type={0x7f:'int',0x7e:'long'}.get(vtype)
                            value='(%s)(%s)'%(enum_info[1],value)
                            is_ref=False;type_tuple=None;type_index=None
                        else:
                            cs_type={0x7f:'int',0x7e:'long',0x7d:'float',0x7c:'double'}.get(vtype)
                            is_ref=False;type_tuple=None;type_index=None
                        if cs_type is None:return None
                        existing=stack_slots.get(slot_address)
                        if existing is not None and (existing['store_op']!=op or existing['cs_type']!=cs_type):
                            return None
                        for old_address,old_slot in stack_slots.items():
                            if old_address!=slot_address and slot_address<old_address+old_slot['width'] and old_address<slot_address+width:
                                return None
                        if existing is None:
                            relative=slot_address-initial_stack_pointer
                            suffix=('p%d'%relative) if relative>=0 else ('m%d'%-relative)
                            name='__wasmSlot_'+suffix
                            existing={'name':name,'store_op':op,'wasm_type':vtype,
                                      'cs_type':cs_type,'width':width,'is_ref':is_ref,
                                      'type_index':type_index,'type_tuple':type_tuple}
                            stack_slots[slot_address]=existing
                        existing['value']=value
                        existing['lanes']=stack_lane_values.get(value)
                        emit('%s = %s;'%(existing['name'],value))
                        continue
                    array_pointer=wasm_array_element_ptr_by_expr.get(address)
                    if array_pointer is not None and atype==0x7f:
                        array_expr,index_expr,element_type,element_size,pointer_offset=array_pointer
                        data_offset=pointer_offset+offset-16
                        if data_offset<0:return None
                        element_delta,relative=divmod(data_offset,element_size)
                        if element_delta:
                            element_index='(%s + %d)'%(index_expr,element_delta)
                        else:element_index=index_expr
                        element_expr='%s[%s]'%(array_expr,element_index)
                        element_info=value_type_info(element_type)
                        if element_info is None:
                            element_name=self.il.type_name(element_type) if element_type else ''
                            element_kind=managed_type(element_type)
                            expected_store={'bool':0x3a,'System.Boolean':0x3a,
                                'byte':0x3a,'System.Byte':0x3a,'sbyte':0x3a,'System.SByte':0x3a,
                                'short':0x3b,'System.Int16':0x3b,'ushort':0x3b,
                                'System.UInt16':0x3b,'char':0x3b,'System.Char':0x3b,
                                'long':0x37,'System.Int64':0x37,'ulong':0x37,
                                'System.UInt64':0x37,'float':0x38,'System.Single':0x38,
                                'double':0x39,'System.Double':0x39}.get(element_name,
                                0x36 if element_kind in ('i','r') else None)
                            if (relative!=0 or element_kind is None or expected_store!=op or
                                    vtype!=wasm_valtype(element_kind)):return None
                            if element_kind=='r':
                                if value=='0':value='null'
                                elif value not in reference_exprs or not expression_assignable_to(value,element_type):return None
                            elif element_name in ('bool','System.Boolean'):
                                if value not in bool_exprs and value not in ('true','false'):
                                    value='(%s != 0)'%value
                            elif element_name in ('byte','System.Byte','sbyte','System.SByte','short','System.Int16','ushort','System.UInt16','char','System.Char'):
                                cast={'System.Byte':'byte','System.SByte':'sbyte','System.Int16':'short',
                                      'System.UInt16':'ushort','System.Char':'char'}.get(element_name,element_name)
                                value='(%s)(%s)'%(cast,value)
                            elif enum_underlying(element_type) is not None:
                                value='(%s)(%s)'%(element_name,value)
                            emit('%s = %s;'%(element_expr,value));continue
                        field=struct_field_at(element_type,relative)
                        if field is None and op==0x37 and vtype==0x7e and relative%4==0 and relative+8<=element_size:
                            bytes_expr='global::System.BitConverter.GetBytes((long)(%s))'%value
                            lane_stores=[]
                            for lane_offset in (0,4):
                                lane_field=struct_field_at(element_type,relative+lane_offset)
                                if (lane_field is None or lane_field[3] or
                                        lane_field[2] not in (0x7f,0x7d) or
                                        lane_field[6] not in (0x36,0x38)):break
                                if lane_field[2]==0x7d and lane_field[6]==0x38:
                                    lane_value='global::System.BitConverter.ToSingle(%s, %d)'%(bytes_expr,lane_offset)
                                elif lane_field[2]==0x7f and lane_field[6]==0x36:
                                    lane_value='global::System.BitConverter.ToInt32(%s, %d)'%(bytes_expr,lane_offset)
                                else:break
                                lane_stores.append((lane_field,lane_value))
                            if len(lane_stores)==2:
                                for lane_field,lane_value in lane_stores:
                                    emit('%s.%s = %s;'%(element_expr,lane_field[0],lane_value))
                                continue
                        if (field is None or field[2]!=vtype or field[6]!=op or
                                field[3]):return None
                        if value in pending_virtual_values:return None
                        if field[1] in ('bool','System.Boolean'):
                            if value not in bool_exprs and value not in ('true','false'):
                                value='(%s != 0)'%value
                        elif field[1] in ('byte','System.Byte','sbyte','System.SByte','short','System.Int16','ushort','System.UInt16','char','System.Char'):
                            cast={'System.Byte':'byte','System.SByte':'sbyte','System.Int16':'short','System.UInt16':'ushort','System.Char':'char'}.get(field[1],field[1])
                            value='(%s)(%s)'%(cast,value)
                        elif enum_underlying(field[7]) is not None:
                            value='(%s)(%s)'%(field[1],value)
                        emit('%s.%s = %s;'%(element_expr,field[0],value))
                        continue
                    array_tuple=reference_type_tuple_by_expr.get(address)
                    if array_tuple is not None and self.il._type_enum(array_tuple)==0x1d and atype==0x7f and offset>=16:
                        element_type=self.il.type_from_ptr(array_tuple[0])
                        element_name=self.il.type_name(element_type) if element_type else ''
                        element_kind=managed_type(element_type)
                        element_size={'bool':1,'System.Boolean':1,'byte':1,'System.Byte':1,
                            'sbyte':1,'System.SByte':1,'short':2,'System.Int16':2,
                            'ushort':2,'System.UInt16':2,'char':2,'System.Char':2,
                            'long':8,'System.Int64':8,'ulong':8,'System.UInt64':8,
                            'double':8,'System.Double':8}.get(element_name,
                            4 if element_kind in ('i','r','f') else None)
                        expected_store={'bool':0x3a,'System.Boolean':0x3a,'byte':0x3a,'System.Byte':0x3a,
                            'sbyte':0x3a,'System.SByte':0x3a,'short':0x3b,'System.Int16':0x3b,
                            'ushort':0x3b,'System.UInt16':0x3b,'char':0x3b,'System.Char':0x3b,
                            'long':0x37,'System.Int64':0x37,'ulong':0x37,'System.UInt64':0x37,
                            'float':0x38,'System.Single':0x38,'double':0x39,'System.Double':0x39}.get(element_name,
                            0x36 if element_kind in ('i','r') else None)
                        element_struct=value_type_info(element_type)
                        if (element_struct is not None and op==0x37 and vtype==0x7e and offset>=16):
                            element_data_offset=offset-16
                            element_index,relative=divmod(element_data_offset,element_struct['size'])
                            if relative%4==0 and relative+8<=element_struct['size']:
                                bytes_expr='global::System.BitConverter.GetBytes((long)(%s))'%value
                                lane_stores=[]
                                for lane_offset in (0,4):
                                    lane_field=struct_field_at(element_type,relative+lane_offset)
                                    if (lane_field is None or lane_field[3] or
                                            lane_field[2] not in (0x7f,0x7d) or
                                            lane_field[6] not in (0x36,0x38)):break
                                    if lane_field[2]==0x7d and lane_field[6]==0x38:
                                        lane_value='global::System.BitConverter.ToSingle(%s, %d)'%(bytes_expr,lane_offset)
                                    elif lane_field[2]==0x7f and lane_field[6]==0x36:
                                        lane_value='global::System.BitConverter.ToInt32(%s, %d)'%(bytes_expr,lane_offset)
                                        if lane_field[1] in ('bool','System.Boolean'):
                                            lane_value='(%s != 0)'%lane_value
                                        elif enum_underlying(lane_field[7]) is not None:
                                            lane_value='(%s)(%s)'%(lane_field[1],lane_value)
                                    else:break
                                    lane_stores.append((lane_field,lane_value))
                                if len(lane_stores)==2:
                                    for lane_field,lane_value in lane_stores:
                                        emit('%s[%d].%s = %s;'%(address,element_index,lane_field[0],lane_value))
                                    continue
                        if element_size and expected_store==op and (offset-16)%element_size==0 and element_kind is not None and vtype==wasm_valtype(element_kind):
                            if element_kind=='r':
                                if value=='0':value='null'
                                elif value not in reference_exprs:return None
                                element_info=reference_type_info(element_type)
                                element_td=element_info[1] if element_info is not None else None
                                if element_td is not None and (value not in reference_type_by_expr or not receiver_is_type(value,element_td)):return None
                            elif element_name in ('bool','System.Boolean'):
                                if value not in bool_exprs and value not in ('true','false'):value='(%s != 0)'%value
                            elif element_name in ('byte','System.Byte','sbyte','System.SByte','short','System.Int16','ushort','System.UInt16','char','System.Char'):
                                cast={'System.Byte':'byte','System.SByte':'sbyte','System.Int16':'short','System.UInt16':'ushort','System.Char':'char'}.get(element_name,element_name)
                                value='(%s)(%s)'%(cast,value)
                            emit('%s[%d] = %s;'%(address,(offset-16)//element_size,value))
                            continue
                    if address in wasm_static_base_by_expr and atype==0x7f:
                        static_type=wasm_static_base_by_expr[address]
                        static_fields=self.il.static_off_names(static_type) or {}
                        entry=static_fields.get(offset)
                        if entry is None:return None
                        field_name,field_type_index=entry
                        field_type=(self.il.types[field_type_index]
                                    if 0<=field_type_index<len(self.il.types) else None)
                        field_name=safe_ident(sanitize(field_name))
                        field_expr=self.il.type_name((static_type,0x12 << 16))+'.'+field_name
                        field_type_name=self.il.type_name(field_type) if field_type else ''
                        field_info=reference_type_info(field_type)
                        field_letter=simple.get(field_type_name)
                        if field_info is not None:
                            if value=='0':value='null'
                            elif value not in reference_exprs:return None
                            expected_td=field_info[1]
                            if expected_td is not None and (value not in reference_type_by_expr or not receiver_is_type(value,expected_td)):
                                return None
                        elif field_type_name in ('bool','System.Boolean'):
                            if value not in bool_exprs and value not in ('true','false'):value='(%s != 0)'%value
                        elif field_letter not in ('i','j','f','d') or vtype!=wasm_valtype(field_letter):return None
                        if field_type_name in ('byte','System.Byte','sbyte','System.SByte','short','System.Int16','ushort','System.UInt16','char','System.Char'):
                            cast={'System.Byte':'byte','System.SByte':'sbyte','System.Int16':'short','System.UInt16':'ushort','System.Char':'char'}.get(field_type_name,field_type_name)
                            value='(%s)(%s)'%(cast,value)
                        emit('%s = %s;'%(field_expr,value))
                        continue
                    base_type=reference_type_by_expr.get(address)
                    active_fields=fields_for_type(base_type) if base_type is not None else None
                    field=(active_fields or {}).get(offset)
                    nested_value_field=value_field_covering(base_type,offset) if field is None and base_type is not None else None
                    if nested_value_field is not None and atype==0x7f:
                        nested_owner=address+'.'+nested_value_field[0]
                        if emit_sret_store(nested_value_field[1],nested_owner,
                                           offset-nested_value_field[3],op,value,vtype):continue
                    store_type={0x36:0x7f,0x37:0x7e,0x38:0x7d,0x39:0x7c,
                                0x3a:0x7f,0x3b:0x7f,0x3c:0x7e,0x3d:0x7e,0x3e:0x7e}[op]
                    float_bits_store=False
                    if (field is not None and field[2]==0x7d and op==0x36 and
                            field[6]==0x38 and vtype==0x7f):
                        raw_float=literal_int(value)
                        if raw_float is not None and -0x80000000<=raw_float<=0xffffffff:
                            decoded_float=struct.unpack('<f',struct.pack('<I',raw_float&0xffffffff))[0]
                            if math.isfinite(decoded_float):
                                value=repr(decoded_float)+'f';vtype=0x7d;float_bits_store=True
                    if (base_type is None or atype!=0x7f or not field or
                            (field[2]!=store_type and not float_bits_store) or
                            (field[6]!=op and not float_bits_store) or
                            (vtype!=store_type and not float_bits_store)):return None
                    if value in pending_virtual_values:
                        resolved=resolve_pending_virtual(value,field[7])
                        if resolved is None:return None
                        value=resolved[0]
                    if field[3]:
                        if value=='0':value='null'
                        elif value not in reference_exprs:return None
                    elif field[1] in ('bool','System.Boolean'):
                        if value not in bool_exprs and value not in ('true','false'):value='(%s != 0)'%value
                    elif field[1] in ('byte','System.Byte','sbyte','System.SByte','short','System.Int16','ushort','System.UInt16','char','System.Char'):
                        cast={'System.Byte':'byte','System.SByte':'sbyte','System.Int16':'short','System.UInt16':'ushort','System.Char':'char'}.get(field[1],field[1])
                        value='(%s)(%s)'%(cast,value)
                    elif enum_underlying(field[7]) is not None:
                        value='(%s)(%s)'%(field[1],value)
                    emit('%s.%s = %s;'%(address,field[0],value))
                elif op in (0x10,0x11):
                    indirect_dynamic=False
                    vtable_slot=None
                    signature=None
                    helper_kind=None
                    if op==0x10:
                        target,pos=_uleb(data,pos,end)
                        wasm_target=self.bin.functions.get(target)
                        if wasm_target is None or wasm_target.type_index>=len(self.bin.types):return None
                        call_params,call_results=self.bin.types[wasm_target.type_index]
                        helper_kind=self._runtime_helper_kind(target)
                        if helper_kind=='delegate_invoke_struct' and \
                                call_params==(0x7f,0x7f,0x7f) and not call_results and len(stack)>=3:
                            delegate_expr=stack[-3][0]
                            argument_address=stack_address_by_expr.get(stack[-2][0])
                            argument_record=(stack_structs.get(argument_address)
                                if argument_address is not None else None)
                            delegate_tuple=reference_type_tuple_by_expr.get(delegate_expr)
                            delegate_td=self.il.td_of_ty(delegate_tuple) if delegate_tuple else None
                            if argument_record is not None and delegate_td is not None and \
                                    0<=delegate_td<len(self.il.meta.typedefs):
                                delegate_def=self.il.meta.typedefs[delegate_td]
                                delegate_args=(self.il._generic_inst_args(delegate_tuple)
                                    if self.il._type_enum(delegate_tuple)==0x15 else None)
                                invokes=[self.il.meta.methods[i] for i in range(delegate_def.method_start,
                                    min(delegate_def.method_start+delegate_def.method_count,len(self.il.meta.methods)))
                                    if self.il.meta.methods[i].name=='Invoke']
                                valid_invoke=len(invokes)==1
                                if valid_invoke:
                                    invoke=invokes[0]
                                    invoke_ret=(self.il.types[invoke.return_type]
                                        if 0<=invoke.return_type<len(self.il.types) else None)
                                    invoke_params=self.il.meta.method_params(invoke)
                                    if delegate_args is not None:
                                        invoke_ret=self.il._subst_closed(invoke_ret,delegate_args,None) if invoke_ret else None
                                    valid_invoke=(len(invoke_params)==1 and invoke_ret is not None and
                                        self.il.type_name(invoke_ret) in ('void','System.Void'))
                                    if valid_invoke:
                                        invoke_type=(self.il.types[invoke_params[0].type]
                                            if 0<=invoke_params[0].type<len(self.il.types) else None)
                                        if delegate_args is not None and invoke_type is not None:
                                            invoke_type=self.il._subst_closed(invoke_type,delegate_args,None)
                                        valid_invoke=(invoke_type is not None and
                                            self.il._closed_type_key(invoke_type)==
                                            self.il._closed_type_key(argument_record['type']))
                                if valid_invoke:
                                    argument_record['used']=True
                                    emit('%s(%s);'%(delegate_expr,argument_record['expr']))
                                    for _ in range(3):stack.pop()
                                    continue
                        if helper_kind=='vtable_struct_dispatch' and \
                                call_params==(0x7f,0x7f,0x7f) and not call_results and len(stack)>=3:
                            virtual_slot=literal_int(stack[-3][0])
                            receiver_expr=stack[-2][0]
                            argument_address=stack_address_by_expr.get(stack[-1][0])
                            argument_record=(stack_structs.get(argument_address)
                                if argument_address is not None else None)
                            receiver_type=reference_type_by_expr.get(receiver_expr)
                            if argument_record is None:
                                argument_type=argument_record['type'] if argument_record else None
                                argument_record=recover_stack_struct(argument_address,argument_type) if argument_type else None
                            if virtual_slot is not None and receiver_type is not None and argument_record is not None:
                                hierarchy=[];owner=receiver_type
                                for _ in range(64):
                                    if owner is None or owner in hierarchy or not 0<=owner<len(self.il.meta.typedefs):break
                                    hierarchy.append(owner)
                                    parent=self.il.meta.typedefs[owner].parent
                                    owner=self.il.td_of_ty(self.il.types[parent]) if 0<=parent<len(self.il.types) else None
                                virtual_candidates=[]
                                for owner_index in hierarchy:
                                    owner_def=self.il.meta.typedefs[owner_index]
                                    for candidate in self.il.meta.methods[owner_def.method_start:
                                            owner_def.method_start+owner_def.method_count]:
                                        if candidate.slot!=virtual_slot or candidate.is_static:continue
                                        candidate_params=self.il.meta.method_params(candidate)
                                        candidate_return=(self.il.types[candidate.return_type]
                                            if 0<=candidate.return_type<len(self.il.types) else None)
                                        if len(candidate_params)!=1 or candidate_return is None or \
                                                self.il.type_name(candidate_return) not in ('void','System.Void'):continue
                                        param_index=candidate_params[0].type
                                        candidate_param=(self.il.types[param_index]
                                            if 0<=param_index<len(self.il.types) else None)
                                        if candidate_param is None or self.il._closed_type_key(candidate_param)!= \
                                                self.il._closed_type_key(argument_record['type']):continue
                                        virtual_candidates.append(candidate)
                                    if virtual_candidates:break
                                if len(virtual_candidates)==1:
                                    candidate=virtual_candidates[0]
                                    value=argument_record['expr'];argument_record['used']=True
                                    expression=None
                                    if candidate.name.startswith('set_'):
                                        owner_def=self.il.meta.typedefs[candidate.declaring]
                                        relative=candidate.index-owner_def.method_start
                                        for property_index in range(owner_def.property_start,
                                                owner_def.property_start+owner_def.property_count):
                                            if not 0<=property_index<len(self.il.meta.properties):continue
                                            property_row=self.il.meta.properties[property_index]
                                            if property_row[2]!=relative:continue
                                            property_name=self.il.meta.getstr(property_row[0])
                                            if '.' in property_name:break
                                            expression='%s.%s = %s;'%(receiver_expr,
                                                safe_ident(property_name),value)
                                            break
                                    if expression is None:
                                        expression='%s.%s(%s);'%(receiver_expr,safe_ident(candidate.name),value)
                                    emit(expression)
                                    for _ in range(3):stack.pop()
                                    continue
                        if helper_kind=='class_init' and call_params==(0x7f,) and not call_results and stack:
                            usage=usage_expr_by_expr.get(stack[-1][0])
                            if usage is not None and usage.get('kind') in (1,2):
                                stack.pop()
                                continue
                        if helper_kind=='castclass' and call_params==(0x7f,0x7f) and \
                                call_results==(0x7f,) and len(stack)>=2:
                            usage=usage_expr_by_expr.get(stack[-1][0])
                            type_tuple=usage.get('type') if usage is not None and usage.get('kind') in (1,2) else None
                            value_expr=stack[-2][0]
                            if type_tuple is not None and (value_expr=='0' or value_expr in reference_exprs):
                                expression='((%s)(%s))'%(self.il.type_name(type_tuple),
                                    'null' if value_expr=='0' else value_expr)
                                stack.pop();stack.pop()
                                reference_exprs.add(expression)
                                type_info=reference_type_info(type_tuple)
                                if type_info is not None and type_info[1] is not None:
                                    reference_type_by_expr[expression]=type_info[1]
                                reference_type_tuple_by_expr[expression]=type_tuple
                                stack.append((expression,0x7f))
                                continue
                        if helper_kind=='array_new' and call_params==(0x7f,0x7f) and call_results==(0x7f,) and len(stack)>=2:
                            usage=usage_expr_by_expr.get(stack[-2][0])
                            type_tuple=usage.get('type') if usage is not None and usage.get('kind') in (1,2) else None
                            array_type_name=self.il.type_name(type_tuple) if type_tuple is not None else ''
                            length,length_type=stack[-1]
                            if type_tuple is not None and self.il._type_enum(type_tuple)==0x1d and \
                                    array_type_name.endswith('[]') and length_type==0x7f and \
                                    usage.get('kind') in (1,2):
                                stack.pop();stack.pop()
                                expression='new %s[%s]'%(array_type_name[:-2],length)
                                type_info=reference_type_info(type_tuple)
                                reference_exprs.add(expression)
                                if type_info is not None and type_info[1] is not None:
                                    reference_type_by_expr[expression]=type_info[1]
                                reference_type_tuple_by_expr[expression]=type_tuple
                                allocated_exprs.add(expression)
                                call_exprs.add(expression)
                                stack.append((expression,0x7f))
                                continue
                        if helper_kind=='box' and call_params==(0x7f,0x7f) and \
                                call_results==(0x7f,) and len(stack)>=2:
                            usage=usage_expr_by_expr.get(stack[-2][0])
                            type_tuple=usage.get('type') if usage is not None and usage.get('kind') in (1,2) else None
                            address_expr=stack[-1][0]
                            address=stack_address_by_expr.get(address_expr)
                            slot=stack_slots.get(address) if address is not None else None
                            value_name=self.il.type_name(type_tuple) if type_tuple is not None else ''
                            letter=managed_type(type_tuple) if type_tuple is not None else None
                            enum_info=enum_underlying(type_tuple) if type_tuple is not None else None
                            if letter is None and enum_info is not None:letter=enum_info[0]
                            if (slot is not None and letter in ('i','j','f','d') and
                                    slot['wasm_type']==wasm_valtype(letter) and
                                    (self.il._type_enum(type_tuple) in (0x02,0x03,0x04,0x05,0x06,
                                                                        0x07,0x08,0x09,0x0a,0x0b,
                                                                        0x0c,0x0d) or enum_info is not None)):
                                value=slot['name']
                                box_casts={'byte':'byte','System.Byte':'byte',
                                    'sbyte':'sbyte','System.SByte':'sbyte',
                                    'short':'short','System.Int16':'short',
                                    'ushort':'ushort','System.UInt16':'ushort',
                                    'char':'char','System.Char':'char',
                                    'uint':'uint','System.UInt32':'uint',
                                    'ulong':'ulong','System.UInt64':'ulong'}
                                if enum_info is not None:
                                    value='(%s)(%s)'%(value_name,value)
                                elif value_name in ('bool','System.Boolean'):
                                    value='(%s != 0)'%value
                                elif value_name in box_casts:
                                    value='(%s)(%s)'%(box_casts[value_name],value)
                                expression='((object)(%s))'%value
                                stack.pop();stack.pop()
                                reference_exprs.add(expression)
                                object_td=self.il._system_object_td()
                                if object_td is not None:
                                    reference_type_by_expr[expression]=object_td
                                    reference_type_tuple_by_expr[expression]=(object_td,0x12 << 16)
                                stack.append((expression,0x7f))
                                continue
                        if helper_kind=='memset' and call_params==(0x7f,0x7f,0x7f) and \
                                call_results==(0x7f,) and len(stack)>=3:
                            destination=stack[-3][0];fill_value=literal_int(stack[-2][0])
                            fill_size=literal_int(stack[-1][0])
                            stack_base=stack_address_by_expr.get(destination)
                            if (stack_base is not None and fill_value==0 and
                                    fill_size is not None and 0<=fill_size<=4096):
                                for _ in range(3):stack.pop()
                                if fill_size:zeroed_stack_ranges.append((stack_base,stack_base+fill_size))
                                stack.append((destination,0x7f))
                                continue
                        if helper_kind=='array_store_check' and call_params==(0x7f,0x7f) and \
                                not call_results and len(stack)>=2:
                            array_expr=stack[-2][0];value_expr=stack[-1][0]
                            array_tuple=reference_type_tuple_by_expr.get(array_expr)
                            element_tuple=(self.il.type_from_ptr(array_tuple[0])
                                if array_tuple is not None and self.il._type_enum(array_tuple)==0x1d else None)
                            element_name=self.il.type_name(element_tuple) if element_tuple is not None else ''
                            if (element_name in ('object','System.Object') and
                                    (value_expr=='0' or value_expr in reference_exprs) and
                                    expression_assignable_to(value_expr,element_tuple)):
                                stack.pop();stack.pop()
                                continue
                        if helper_kind=='object_new' and call_params==(0x7f,) and call_results==(0x7f,) and stack:
                            usage=usage_expr_by_expr.get(stack[-1][0])
                            type_tuple=usage.get('type') if usage is not None and usage.get('kind') in (1,2) else None
                            type_info=reference_type_info(type_tuple) if type_tuple is not None else None
                            type_index=type_info[1] if type_info is not None else None
                            if type_index is not None and type_tuple is not None:
                                type_def=self.il.meta.typedefs[type_index]
                                if not type_def.is_valuetype and not (type_def.flags & (0x20|0x80)):
                                    type_name=self.il.type_name(type_tuple)
                                    if type_name!='object':
                                        stack.pop()
                                        expression='new %s()'%type_name
                                        reference_exprs.add(expression)
                                        reference_type_by_expr[expression]=type_index
                                        reference_type_tuple_by_expr[expression]=type_tuple
                                        allocated_exprs.add(expression)
                                        call_exprs.add(expression)
                                        stack.append((expression,0x7f))
                                        continue
                        candidate_source=self.methods_by_function.get(target,())
                    else:
                        signature,pos=_uleb(data,pos,end); table_index,pos=_uleb(data,pos,end)
                        if table_index!=0 or not stack or signature>=len(self.bin.types):return None
                        table_value,table_type=stack.pop()
                        if table_type!=0x7f:return None
                        call_params,call_results=self.bin.types[signature]
                        delegate_table=delegate_field_by_expr.get(table_value)
                        if delegate_table is not None and delegate_table[1]==12:
                            delegate_expr=delegate_table[0];delegate_tuple=delegate_table[2]
                            delegate_td=self.il.td_of_ty(delegate_tuple) if delegate_tuple is not None else None
                            delegate_args=(self.il._generic_inst_args(delegate_tuple)
                                if delegate_tuple is not None and self.il._type_enum(delegate_tuple)==0x15 else ())
                            invoke_methods=[]
                            if delegate_td is not None and 0<=delegate_td<len(self.il.meta.typedefs):
                                delegate_def=self.il.meta.typedefs[delegate_td]
                                invoke_methods=[self.il.meta.methods[i] for i in range(delegate_def.method_start,
                                    min(delegate_def.method_start+delegate_def.method_count,len(self.il.meta.methods)))
                                    if self.il.meta.methods[i].name=='Invoke']
                            if delegate_args is not None and len(invoke_methods)==1:
                                invoke=invoke_methods[0];invoke_params=self.il.meta.method_params(invoke)
                                invoke_return=(self.il.types[invoke.return_type]
                                    if 0<=invoke.return_type<len(self.il.types) else None)
                                if delegate_args:invoke_return=self.il._subst_closed(invoke_return,delegate_args,None)
                                closed_params=[]
                                for parameter in invoke_params:
                                    parameter_type=(self.il.types[parameter.type]
                                        if 0<=parameter.type<len(self.il.types) else None)
                                    if delegate_args and parameter_type is not None:
                                        parameter_type=self.il._subst_closed(parameter_type,delegate_args,None)
                                    closed_params.append(parameter_type)
                                start=len(stack)-len(call_params)
                                matching_fields=(start>=0 and len(call_params)==len(closed_params)+2 and
                                    len(stack)>=len(call_params) and call_params[0]==0x7f and
                                    call_params[-1]==0x7f and
                                    delegate_field_by_expr.get(stack[start][0],(None,None,None))[:2]==(delegate_expr,32) and
                                    delegate_field_by_expr.get(stack[-1][0],(None,None,None))[:2]==(delegate_expr,20))
                                invoke_result_kind=managed_type(invoke_return) if invoke_return is not None else None
                                invoke_result_struct=value_type_info(invoke_return)
                                invoke_result_letter=('i' if invoke_result_kind=='r' else invoke_result_kind)
                                expected_results=(() if invoke_result_letter=='v' else
                                    ({'i':0x7f,'j':0x7e,'f':0x7d,'d':0x7c}.get(invoke_result_letter),))
                                matching_signature=(invoke_return is not None and invoke_result_struct is None and
                                    invoke_result_kind is not None and tuple(call_results)==tuple(expected_results))
                                invoke_wasm_params=[]
                                if matching_signature:
                                    for parameter_type in closed_params:
                                        if parameter_type is None:
                                            matching_signature=False;break
                                        parameter_letter=managed_type(parameter_type)
                                        if parameter_letter is None:
                                            enum_info=enum_underlying(parameter_type)
                                            parameter_letter=enum_info[0] if enum_info is not None else None
                                        parameter_wasm=wasm_valtype(parameter_letter) if parameter_letter else None
                                        invoke_wasm_params.append(parameter_wasm)
                                    matching_signature=(matching_signature and all(x is not None for x in invoke_wasm_params) and
                                        tuple(call_params[1:-1])==tuple(invoke_wasm_params))
                                if matching_fields and matching_signature:
                                    invoke_arguments=[];valid_arguments=True
                                    for parameter_type,wasm_param,argument in zip(closed_params,invoke_wasm_params,
                                            stack[start+1:start+1+len(closed_params)]):
                                        argument_expr,argument_type=argument
                                        parameter_letter=managed_type(parameter_type)
                                        parameter_name=self.il.type_name(parameter_type)
                                        enum_info=enum_underlying(parameter_type)
                                        if enum_info is not None:
                                            if argument_type!=wasm_param:valid_arguments=False;break
                                            argument_expr='(%s)(%s)'%(parameter_name,argument_expr)
                                        elif parameter_letter=='r':
                                            if argument_expr=='0':argument_expr='null'
                                            elif argument_expr not in reference_exprs or not expression_assignable_to(argument[0],parameter_type):
                                                valid_arguments=False;break
                                        elif parameter_name in ('bool','System.Boolean'):
                                            if argument_expr not in bool_exprs and argument_expr not in ('true','false'):
                                                argument_expr='(%s != 0)'%argument_expr
                                        elif parameter_letter not in ('i','j','f','d') or argument_type!=wasm_param:
                                            valid_arguments=False;break
                                        invoke_arguments.append(argument_expr)
                                    if valid_arguments:
                                        invoke_expression='%s(%s)'%(delegate_expr,', '.join(invoke_arguments))
                                        if invoke_result_letter=='v':
                                            emit(invoke_expression+';')
                                        else:
                                            call_exprs.add(invoke_expression)
                                            if invoke_result_kind=='r':
                                                reference_exprs.add(invoke_expression)
                                                reference_info=reference_type_info(invoke_return)
                                                if reference_info is not None and reference_info[1] is not None:
                                                    reference_type_by_expr[invoke_expression]=reference_info[1]
                                                reference_type_tuple_by_expr[invoke_expression]=invoke_return
                                            elif invoke_result_kind=='i' and self.il.type_name(invoke_return) in ('bool','System.Boolean'):
                                                bool_exprs.add(invoke_expression)
                                            elif enum_underlying(invoke_return) is not None:
                                                enum_type_by_expr[invoke_expression]=invoke_return
                                        del stack[start:]
                                        if invoke_result_letter!='v':stack.append((invoke_expression,{'i':0x7f,'j':0x7e,'f':0x7d,'d':0x7c}[invoke_result_letter]))
                                        continue
                        vtable_slot=vtable_slot_by_expr.get(table_value)
                        try:table_slot=int(table_value,0)
                        except ValueError:
                            indirect_dynamic=True
                            target=None
                        else:
                            target=self.bin.table_function(table_slot)
                            if target is None:return None
                            wasm_func=self.bin.functions.get(target)
                            if wasm_func is None or wasm_func.type_index!=signature:return None
                        if indirect_dynamic:
                            if len(call_params)<2 or len(stack)<len(call_params):return None
                            receiver=stack[-len(call_params)][0]
                            receiver_type=reference_type_by_expr.get(receiver)
                            if receiver_type is None:
                                receiver_tuple=reference_type_tuple_by_expr.get(receiver)
                                receiver_info=reference_type_info(receiver_tuple)
                                if receiver_info is not None:receiver_type=receiver_info[1]
                            if receiver_type is None:return None
                            hierarchy=[]
                            parent_type=receiver_type
                            for _ in range(64):
                                if parent_type in hierarchy or not 0<=parent_type<len(self.il.meta.typedefs):break
                                hierarchy.append(parent_type)
                                parent_td=self.il.meta.typedefs[parent_type]
                                pi=parent_td.parent
                                parent_type=(self.il.td_of_ty(self.il.types[pi])
                                             if 0<=pi<len(self.il.types) else None)
                                if parent_type is None:break
                            candidate_source=[m for ti in hierarchy
                                for m in self.il.meta.methods[self.il.meta.typedefs[ti].method_start:
                                                             self.il.meta.typedefs[ti].method_start+self.il.meta.typedefs[ti].method_count]]
                        else:
                            candidate_source=self.methods_by_function.get(target,())
                    def receiver_is_type(expr,declaring):
                        owner=reference_type_by_expr.get(expr)
                        if owner is None:
                            value_type=value_type_by_expr.get(expr)
                            if value_type is not None:owner=self.il.td_of_ty(value_type)
                        if owner is None:
                            struct_pointer=managed_struct_pointer_by_expr.get(expr)
                            if struct_pointer is not None:
                                member=struct_pointer_member(expr)
                                owner=self.il.td_of_ty(member[1] if member is not None else struct_pointer[0])
                        if owner is None:
                            address=stack_address_by_expr.get(expr)
                            record=stack_structs.get(address) if address is not None else None
                            if record is not None:owner=record.get('td')
                        visited=set()
                        for _ in range(64):
                            if owner==declaring:return True
                            if owner is None or owner in visited or not 0<=owner<len(self.il.meta.typedefs):return False
                            visited.add(owner)
                            parent=self.il.meta.typedefs[owner].parent
                            owner=self.il.td_of_ty(self.il.types[parent]) if 0<=parent<len(self.il.types) else None
                        return False
                    def resolve_pending_virtual(value,expected_type):
                        pending=pending_virtual_values.get(value)
                        if pending is None:return None
                        expected_key=self.il._closed_type_key(expected_type) if expected_type is not None else None
                        if pending['resolved'] is not None:
                            expression,result_type=pending['resolved']
                            if expected_key is not None and self.il._closed_type_key(result_type)!=expected_key:return None
                            return expression,result_type
                        matches=[]
                        for option in pending['candidates']:
                            result_type=self.il.types[option.return_type] if 0<=option.return_type<len(self.il.types) else None
                            if result_type is None:continue
                            result_type_kind=managed_type(result_type)
                            result_letter='i' if result_type_kind=='r' else result_type_kind
                            if result_letter is None or (result_letter=='v') or \
                                    {'i':0x7f,'j':0x7e,'f':0x7d,'d':0x7c}.get(result_letter)!=pending['wasm_result']:
                                continue
                            if expected_key is not None and self.il._closed_type_key(result_type)!=expected_key:continue
                            matches.append((option,result_type))
                        if len(matches)!=1:return None
                        option,result_type=matches[0]
                        receiver=pending['receiver']
                        expression=None
                        if option.name.startswith('get_'):
                            owner=self.il.meta.typedefs[option.declaring]
                            relative=option.index-owner.method_start
                            for property_index in range(owner.property_start,owner.property_start+owner.property_count):
                                if not 0<=property_index<len(self.il.meta.properties):continue
                                property_row=self.il.meta.properties[property_index]
                                if property_row[1]!=relative:continue
                                raw_property=self.il.meta.getstr(property_row[0])
                                if '.' in raw_property:break
                                expression=receiver+'.'+safe_ident(raw_property)
                                break
                        if expression is None:
                            expression=receiver+'.'+safe_ident(option.name)+'()'
                        pending['resolved']=(expression,result_type)
                        call_exprs.add(expression)
                        result_kind=managed_type(result_type)
                        if result_kind=='r':
                            reference_exprs.add(expression)
                            result_info=reference_type_info(result_type)
                            if result_info is not None and result_info[1] is not None:
                                reference_type_by_expr[expression]=result_info[1]
                            reference_type_tuple_by_expr[expression]=result_type
                        elif self.il.type_name(result_type) in ('bool','System.Boolean'):
                            bool_exprs.add(expression)
                        return expression,result_type
                    delegate_call_arity=(3 if helper_kind=='delegate_ctor' and
                        call_params==(0x7f,0x7f,0x7f) and not call_results else
                        4 if call_params==(0x7f,0x7f,0x7f,0x7f) and not call_results else 0)
                    if op==0x10 and delegate_call_arity and len(stack)>=delegate_call_arity:
                        delegate_expr=stack[-delegate_call_arity][0]
                        target_expr=stack[-delegate_call_arity+1][0]
                        method_position=-1 if delegate_call_arity==3 else -2
                        method_usage=usage_expr_by_expr.get(stack[method_position][0])
                        trailing_ok=(delegate_call_arity==3 or stack[-1][0]=='0')
                        if method_usage is not None and method_usage.get('kind')==3 and \
                                trailing_ok and delegate_expr in allocated_locals:
                            method_index=method_usage.get('method')
                            delegate_tuple=reference_type_tuple_by_expr.get(delegate_expr)
                            delegate_info=reference_type_info(delegate_tuple) if delegate_tuple else None
                            delegate_td_index=delegate_info[1] if delegate_info else None
                            target_method=(self.il.meta.methods[method_index]
                                           if isinstance(method_index,int) and 0<=method_index<len(self.il.meta.methods) else None)
                            delegate_args=(self.il._generic_inst_args(delegate_tuple)
                                           if delegate_tuple and self.il._type_enum(delegate_tuple)==0x15 else ())
                            delegate_base=delegate_td_index
                            is_delegate=False
                            seen_delegate=set()
                            for _ in range(64):
                                if delegate_base is None or delegate_base in seen_delegate or not 0<=delegate_base<len(self.il.meta.typedefs):break
                                seen_delegate.add(delegate_base)
                                delegate_def=self.il.meta.typedefs[delegate_base]
                                if delegate_def.namespace=='System' and delegate_def.name in ('Delegate','MulticastDelegate'):
                                    is_delegate=True;break
                                parent_index=delegate_def.parent
                                delegate_base=(self.il.td_of_ty(self.il.types[parent_index])
                                               if 0<=parent_index<len(self.il.types) else None)
                            invokes=[]
                            if delegate_td_index is not None:
                                delegate_def=self.il.meta.typedefs[delegate_td_index]
                                invokes=[self.il.meta.methods[i] for i in range(delegate_def.method_start,
                                    min(delegate_def.method_start+delegate_def.method_count,len(self.il.meta.methods)))
                                    if self.il.meta.methods[i].name=='Invoke']
                            valid_delegate=(is_delegate and len(invokes)==1 and target_method is not None and
                                not target_method.is_static and target_expr in reference_exprs and
                                receiver_is_type(target_expr,target_method.declaring) and
                                delegate_expr in allocated_locals)
                            if valid_delegate:
                                invoke=invokes[0]
                                invoke_params=self.il.meta.method_params(invoke)
                                target_params=self.il.meta.method_params(target_method)
                                invoke_ret=self.il.types[invoke.return_type] if 0<=invoke.return_type<len(self.il.types) else None
                                target_ret=self.il.types[target_method.return_type] if 0<=target_method.return_type<len(self.il.types) else None
                                invoke_ret=self.il._subst_closed(invoke_ret,delegate_args,None) if delegate_args else invoke_ret
                                same_signature=(len(invoke_params)==len(target_params) and invoke_ret is not None and target_ret is not None and
                                    self.il._closed_type_key(invoke_ret)==self.il._closed_type_key(target_ret))
                                if same_signature:
                                    for invoke_param,target_param in zip(invoke_params,target_params):
                                        invoke_type=self.il.types[invoke_param.type] if 0<=invoke_param.type<len(self.il.types) else None
                                        target_type=self.il.types[target_param.type] if 0<=target_param.type<len(self.il.types) else None
                                        if delegate_args:invoke_type=self.il._subst_closed(invoke_type,delegate_args,None)
                                        if invoke_type is None or target_type is None or self.il._closed_type_key(invoke_type)!=self.il._closed_type_key(target_type):
                                            same_signature=False;break
                                if same_signature:
                                    delegate_type_name=self.il.type_name(delegate_tuple)
                                    ctor_line='%s = new %s();'%(delegate_expr,delegate_type_name)
                                    replacement='%s = new %s(%s.%s);'%(delegate_expr,delegate_type_name,
                                        target_expr,target_method.name)
                                    statement_index=next((i for i in range(len(statements)-1,-1,-1)
                                        if statements[i]==ctor_line),None)
                                    if statement_index is not None:
                                        statements[statement_index]=replacement
                                        for _ in call_params:stack.pop()
                                        continue
                    candidates=[]
                    resolved_method_context=None
                    for candidate in candidate_source:
                        if candidate.generic_container!=-1 or candidate.name=='.cctor' or \
                                ('.' in candidate.name and candidate.name!='.ctor'):
                            continue
                        if indirect_dynamic and (candidate.is_static or candidate.slot==0xffff):continue
                        if indirect_dynamic and vtable_slot is not None and candidate.slot!=vtable_slot:continue
                        owner_td=(self.il.meta.typedefs[candidate.declaring]
                                  if 0<=candidate.declaring<len(self.il.meta.typedefs) else None)
                        if owner_td is None or owner_td.generic_container!=-1:continue
                        same_owner=candidate.declaring==typedef.index
                        nested_access=False
                        nested_type=typedef
                        seen_nested=set()
                        for _ in range(64):
                            parent_index=nested_type.declaring
                            if parent_index==candidate.declaring:
                                nested_access=True;break
                            if parent_index<0 or parent_index in seen_nested or \
                                    not 0<=parent_index<len(self.il.meta.typedefs):break
                            seen_nested.add(parent_index)
                            nested_type=self.il.meta.typedefs[parent_index]
                        if not nested_access and not same_owner:
                            nested_access=captured_receiver('this',candidate.declaring) is not None
                        access=candidate.flags & 7
                        if candidate.is_static:
                            if not same_owner and not nested_access and \
                                    (access not in (3,6) or owner_td.declaring>=0):continue
                        elif not same_owner:
                            if not nested_access and (access not in (3,6) or owner_td.declaring>=0):continue
                        cparams=self.il.meta.method_params(candidate)
                        ctype=self.il.types[candidate.return_type] if 0<=candidate.return_type<len(self.il.types) else None
                        cresult_kind=managed_type(ctype)
                        cresult_struct=value_type_info(ctype)
                        if cresult_kind is None and cresult_struct is None:continue
                        cresult='s' if cresult_struct is not None else ('i' if cresult_kind=='r' else cresult_kind)
                        cbase=0 if candidate.is_static else 1
                        csret=1 if cresult_struct is not None else 0
                        cneed=csret+cbase+len(cparams)+1
                        if len(call_params)!=cneed or len(stack)<cneed:continue
                        cexpected=() if cresult in ('v','s') else ({'i':0x7f,'j':0x7e,'f':0x7d,'d':0x7c}[cresult],)
                        if tuple(call_results)!=tuple(cexpected):continue
                        matches=True
                        for parameter_index,(parameter,wasm_param) in enumerate(zip(
                                cparams,call_params[csret+cbase:csret+cbase+len(cparams)])):
                            raw_ptype=self.il.types[parameter.type] if 0<=parameter.type<len(self.il.types) else None
                            is_byref=bool(raw_ptype is not None and ((raw_ptype[1]>>29)&1))
                            ptype=(raw_ptype[0],raw_ptype[1]&~(1<<29)) if is_byref else raw_ptype
                            arg_expr=stack[-cneed+csret+cbase+parameter_index][0]
                            param_struct=value_type_info(ptype)
                            if param_struct is not None:
                                arg_address=stack_address_by_expr.get(arg_expr)
                                arg_struct=stack_structs.get(arg_address) if arg_address is not None else None
                                if arg_struct is None:
                                    arg_struct=recover_stack_struct(arg_address,ptype)
                                struct_matches=(arg_struct is not None and
                                    self.il._closed_type_key(arg_struct['type'])==self.il._closed_type_key(ptype))
                                zeroed_byref=(is_byref and stack_range_zeroed(arg_address,param_struct['size']))
                                if (wasm_param!=0x7f or not (struct_matches or zeroed_byref) or
                                        (arg_struct is not None and not struct_matches)):
                                    matches=False;break
                                continue
                            letter=managed_type(ptype)
                            if letter is None:
                                enum_info=enum_underlying(ptype)
                                letter=enum_info[0] if enum_info is not None else None
                            if is_byref:
                                if wasm_param!=0x7f:
                                    matches=False;break
                                if arg_expr in byref_parameter_exprs:
                                    continue
                                arg_address=stack_address_by_expr.get(arg_expr)
                                slot=stack_slots.get(arg_address) if arg_address is not None else None
                                width=byref_storage_width(ptype,letter)
                                slot_matches=(slot is not None and width is not None and slot['width']>=width and
                                    (slot['cs_type']==self.il.type_name(ptype) or
                                     (slot['value']=='0' and letter in ('i','j','f','d'))))
                                if letter=='r' and slot is not None:
                                    slot_matches=(slot['is_ref'] and slot.get('type_tuple') is not None and
                                        expression_assignable_type(slot['type_tuple'],ptype))
                                if (slot_matches or (letter in ('i','j','f','d') and
                                        stack_range_zeroed(arg_address,width))):
                                    continue
                                matches=False;break
                            if letter is None or wasm_param!=wasm_valtype(letter):
                                matches=False;break
                            if letter=='r' and not expression_assignable_to(arg_expr,ptype):
                                matches=False;break
                        if not matches:continue
                        if not candidate.is_static:
                            receiver=stack[-cneed+csret][0]
                            if not receiver_is_type(receiver,candidate.declaring):
                                receiver=captured_receiver(receiver,candidate.declaring)
                                if receiver is None:continue
                        candidates.append(candidate)
                    if stack:
                        method_ref=usage_expr_by_expr.get(stack[-1][0])
                        if method_ref is not None and method_ref.get('kind')==6:
                            spec_index=method_ref.get('idx')
                            specs=getattr(self.il,'method_specs',())
                            if isinstance(spec_index,int) and 0<=spec_index<len(specs):
                                spec=specs[spec_index]
                                method_index,class_inst,method_inst=spec
                                if 0<=method_index<len(self.il.meta.methods):
                                    metadata_callee=self.il.meta.methods[method_index]
                                    class_args=self.il._method_spec_type_args(class_inst)
                                    method_args=self.il._method_spec_type_args(method_inst)
                                    owner_td=(self.il.meta.typedefs[metadata_callee.declaring]
                                              if 0<=metadata_callee.declaring<len(self.il.meta.typedefs) else None)
                                    access=metadata_callee.flags & 7
                                    accessible=(metadata_callee.declaring==typedef.index or
                                        (access in (3,6) and owner_td is not None and owner_td.declaring<0))
                                    method_params=self.il.meta.method_params(metadata_callee)
                                    call_base=0 if metadata_callee.is_static else 1
                                    method_generic_count=(self.il.meta.generic_containers[metadata_callee.generic_container][1]
                                        if metadata_callee.generic_container!=-1 and
                                           0<=metadata_callee.generic_container<len(self.il.meta.generic_containers) else 0)
                                    type_args_ok=(owner_td is not None and accessible and
                                        (owner_td.generic_container==-1 or class_args is not None) and
                                        (metadata_callee.generic_container==-1 or
                                         (method_args is not None and len(method_args)==method_generic_count)))
                                    closed_params=[]
                                    if type_args_ok:
                                        for parameter in method_params:
                                            ptype=self.il.types[parameter.type] if 0<=parameter.type<len(self.il.types) else None
                                            ptype=self.il._subst_closed(ptype,class_args,method_args) if ptype is not None else None
                                            if ptype is None:
                                                type_args_ok=False;break
                                            closed_params.append(ptype)
                                    raw_return=(self.il.types[metadata_callee.return_type]
                                        if 0<=metadata_callee.return_type<len(self.il.types) else None)
                                    closed_return=(self.il._subst_closed(raw_return,class_args,method_args)
                                        if raw_return is not None else None)
                                    result_kind=managed_type(closed_return) if type_args_ok else None
                                    result_letter='i' if result_kind=='r' else result_kind
                                    expected=() if result_letter=='v' else ({'i':0x7f,'j':0x7e,'f':0x7d,'d':0x7c}.get(result_letter),)
                                    method_context_count=0
                                    if type_args_ok and (class_args is not None or method_args is not None):
                                        argument_start=len(stack)-len(call_params)
                                        context_start=argument_start+call_base+len(method_params)
                                        contexts=stack[context_start:context_start+2]
                                        if (len(call_params)==call_base+len(method_params)+3 and
                                                call_params[-3:-1]==(0x7f,0x7f) and
                                                len(contexts)==2 and contexts==[('0',0x7f),('0',0x7f)]):
                                            method_context_count=2
                                    signature_ok=(type_args_ok and result_kind is not None and
                                        len(call_params)==call_base+len(method_params)+method_context_count+1 and
                                        len(stack)>=len(call_params) and tuple(call_results)==tuple(expected))
                                    if signature_ok:
                                        for closed_type,wasm_param in zip(closed_params,
                                                call_params[call_base:call_base+len(method_params)]):
                                            letter=managed_type(closed_type)
                                            if letter is None or wasm_param!=wasm_valtype(letter):
                                                signature_ok=False;break
                                    if signature_ok and not metadata_callee.is_static:
                                        signature_ok=receiver_is_type(stack[-len(call_params)][0],metadata_callee.declaring)
                                    if signature_ok:
                                        candidates=[metadata_callee]
                                        resolved_method_context=(class_args,method_args)
                    if len(candidates)>1 and indirect_dynamic and len(call_results)==1 and \
                            call_results[0]==0x7f and len(call_params)==2 and len(stack)>=len(call_params):
                        receiver_expr=stack[-len(call_params)][0]
                        getter_candidates=[candidate for candidate in candidates
                            if not candidate.is_static and not self.il.meta.method_params(candidate) and
                               receiver_is_type(receiver_expr,candidate.declaring)]
                        if len(getter_candidates)==len(candidates) and len(getter_candidates)>1:
                            pending_virtual_index+=1
                            pending_name='__wasm_pending_virtual_%d'%pending_virtual_index
                            for _ in call_params:stack.pop()
                            pending_virtual_values[pending_name]={
                                'receiver':receiver_expr,'candidates':tuple(getter_candidates),
                                'wasm_result':call_results[0],'resolved':None}
                            stack.append((pending_name,call_results[0]))
                            continue
                    if len(candidates)>1:
                        if not indirect_dynamic:
                            receiver_expr=stack[-len(call_params)][0] if call_params and len(stack)>=len(call_params) else None
                            receiver_type=reference_type_by_expr.get(receiver_expr)
                            hierarchy=[]
                            for _ in range(64):
                                if receiver_type is None or receiver_type in hierarchy or not 0<=receiver_type<len(self.il.meta.typedefs):break
                                hierarchy.append(receiver_type)
                                parent=self.il.meta.typedefs[receiver_type].parent
                                receiver_type=(self.il.td_of_ty(self.il.types[parent])
                                               if 0<=parent<len(self.il.types) else None)
                        for hierarchy_type in hierarchy:
                            nearest=[candidate for candidate in candidates if candidate.declaring==hierarchy_type]
                            if nearest:
                                candidates=nearest;break
                    if method.name=='.ctor' and candidates and call_params and len(stack)>=len(call_params):
                        ctor_receiver=stack[-len(call_params)][0]
                        empty_ctors=all(not candidate.is_static and candidate.name=='.ctor' and
                            not self.il.meta.method_params(candidate) and
                            self.il.type_name(self.il.types[candidate.return_type])=='void' and
                            self._trivial_return(candidate,target)==[] for candidate in candidates)
                        if ctor_receiver=='this' and empty_ctors:
                            for _ in call_params:stack.pop()
                            continue
                    if len(candidates)>1:
                        consensus=[]
                        for candidate in candidates:
                            ctype=self.il.types[candidate.return_type] if 0<=candidate.return_type<len(self.il.types) else None
                            consensus.append((candidate.name,candidate.is_static,
                                candidate.declaring if candidate.is_static else None,
                                self.il._closed_type_key(ctype) if ctype is not None else None))
                        if consensus and all(shape==consensus[0] for shape in consensus):
                            candidates=[candidates[0]]
                    if any(candidate.name=='.ctor' for candidate in candidates):
                        if len(call_params)>=2 and len(stack)>=len(call_params):
                            ctor_receiver=stack[-len(call_params)][0]
                            ctor_candidates=[candidate for candidate in candidates if candidate.name=='.ctor']
                            parent_index=typedef.parent
                            parent_type=(self.il.td_of_ty(self.il.types[parent_index])
                                if 0<=parent_index<len(self.il.types) else None)
                            if ctor_receiver=='this' and parent_type is not None and \
                                    all(candidate.declaring==parent_type and
                                        not self.il.meta.method_params(candidate)
                                        for candidate in ctor_candidates):
                                for _ in call_params:stack.pop()
                                continue
                            if ctor_receiver in allocated_exprs or ctor_receiver in allocated_locals:
                                if ctor_candidates and all(not self.il.meta.method_params(candidate)
                                    and receiver_is_type(ctor_receiver,candidate.declaring)
                                    for candidate in ctor_candidates):
                                    for _ in call_params:stack.pop()
                                    continue
                        return None
                    if len(candidates)!=1:return None
                    callee=candidates[0]
                    callee_params=self.il.meta.method_params(callee)
                    callee_type=self.il.types[callee.return_type] if 0<=callee.return_type<len(self.il.types) else None
                    if resolved_method_context is not None and callee_type is not None:
                        callee_type=self.il._subst_closed(callee_type,*resolved_method_context)
                    callee_result_name=self.il.type_name(callee_type) if callee_type else 'void'
                    callee_kind=managed_type(callee_type)
                    callee_struct=value_type_info(callee_type)
                    if callee_kind is None and callee_struct is None:return None
                    callee_letter=('s' if callee_struct is not None else
                                   ('i' if callee_kind=='r' else callee_kind))
                    if not indirect_dynamic:
                        wasm_target=self.bin.functions.get(target)
                        if wasm_target is None or wasm_target.type_index>=len(self.bin.types):return None
                        call_params,call_results=self.bin.types[wasm_target.type_index]
                    call_base=0 if callee.is_static else 1
                    call_sret=1 if callee_struct is not None else 0
                    call_context_count=0
                    ordinary_need=call_sret+call_base+len(callee_params)+1
                    if (resolved_method_context is not None and len(call_params)==ordinary_need+2 and
                            call_params[-3:-1]==(0x7f,0x7f) and len(stack)>=len(call_params) and
                            stack[-3: -1]==[('0',0x7f),('0',0x7f)]):
                        call_context_count=2
                    need=ordinary_need+call_context_count
                    if len(call_params)!=need:return None
                    expected=() if callee_letter in ('v','s') else ({'i':0x7f,'j':0x7e,'f':0x7d,'d':0x7c}[callee_letter],)
                    if tuple(call_results)!=tuple(expected):return None
                    if len(stack)<need:return None
                    values=[stack.pop() for _ in range(need)][::-1]
                    call_args=values[:-1]  # trailing Il2CppMethodInfo*
                    if call_context_count:
                        if call_args[-call_context_count:]!=[('0',0x7f),('0',0x7f)]:return None
                        del call_args[-call_context_count:]
                    sret_address=None
                    sret_destination_expr=None
                    if call_sret:
                        sret_pointer=call_args.pop(0)[0]
                        sret_address=stack_address_by_expr.get(sret_pointer)
                        sret_destination_expr=sret_lvalue(sret_pointer,callee_type)
                        if sret_address is None and sret_destination_expr is None:return None
                    callee_td=self.il.meta.typedefs[callee.declaring]
                    call_receiver=None
                    if not callee.is_static:
                        call_receiver=call_args.pop(0)[0]
                        struct_pointer=managed_struct_pointer_by_expr.get(call_receiver)
                        pointer_member=(struct_pointer_member(call_receiver)
                                        if struct_pointer is not None else None)
                        if (pointer_member is not None and
                                (self.il.td_of_ty(pointer_member[1])==callee.declaring or
                                 receiver_is_type(pointer_member[0],callee.declaring))):
                            call_receiver=pointer_member[0]
                            member_type=pointer_member[1]
                            member_info=reference_type_info(member_type)
                            if member_info is not None:
                                reference_exprs.add(call_receiver)
                                if member_info[1] is not None:reference_type_by_expr[call_receiver]=member_info[1]
                                reference_type_tuple_by_expr[call_receiver]=member_type
                            elif value_type_info(member_type) is not None:
                                value_type_by_expr[call_receiver]=member_type
                        elif struct_pointer is not None and self.il.td_of_ty(struct_pointer[0])==callee.declaring:
                            call_receiver=struct_pointer[1]
                        else:
                            receiver_address=stack_address_by_expr.get(call_receiver)
                            receiver_struct=stack_structs.get(receiver_address) if receiver_address is not None else None
                            if receiver_struct is not None and receiver_struct.get('td')==callee.declaring:
                                call_receiver=receiver_struct['expr']
                        if not receiver_is_type(call_receiver,callee.declaring):
                            call_receiver=captured_receiver(call_receiver,callee.declaring)
                            if call_receiver is None:return None
                    rendered_args=[]
                    byref_local_index=0
                    for arg,parameter,wasm_param in zip(call_args,callee_params,
                            call_params[call_sret+call_base:call_sret+call_base+len(callee_params)]):
                        raw_ptype=self.il.types[parameter.type] if 0<=parameter.type<len(self.il.types) else None
                        if resolved_method_context is not None and raw_ptype is not None:
                            raw_ptype=self.il._subst_closed(raw_ptype,*resolved_method_context)
                        is_byref=bool(raw_ptype is not None and ((raw_ptype[1]>>29)&1))
                        ptype=(raw_ptype[0],raw_ptype[1]&~(1<<29)) if is_byref else raw_ptype
                        pname=self.il.type_name(ptype) if ptype else ''
                        param_struct=value_type_info(ptype)
                        value=arg[0]
                        if is_byref:
                            if arg[1]!=0x7f or wasm_param!=0x7f:return None
                            if value in byref_parameter_exprs:
                                known=managed_byref_pointer_by_expr.get(value)
                                struct_pointer=managed_struct_pointer_by_expr.get(value)
                                known_type=(known[0] if known is not None else
                                            (struct_pointer[0] if struct_pointer is not None else None))
                                if known_type is not None and self.il._closed_type_key(known_type)!=self.il._closed_type_key(ptype):return None
                                rendered_args.append('ref '+value);continue
                            arg_address=stack_address_by_expr.get(value)
                            if arg_address is None:return None
                            if param_struct is not None:
                                arg_struct=stack_structs.get(arg_address)
                                if arg_struct is None:arg_struct=recover_stack_struct(arg_address,ptype)
                                struct_matches=(arg_struct is not None and
                                    self.il._closed_type_key(arg_struct['type'])==self.il._closed_type_key(ptype))
                                if not struct_matches and not stack_range_zeroed(arg_address,param_struct['size']):return None
                                byref_local_index+=1;local_name='__wasmByRefStruct%d'%byref_local_index
                                extra_local_decls[local_name]=pname
                                if struct_matches:
                                    emit('%s = %s;'%(local_name,arg_struct['expr']))
                                    arg_struct['used']=True
                                stack_structs[arg_address]={'expr':local_name,'type':ptype,
                                    'td':param_struct['td'],'size':param_struct['size'],'used':False}
                                value_type_by_expr[local_name]=ptype
                                rendered_args.append('ref '+local_name);continue
                            letter=managed_type(ptype)
                            enum_info=enum_underlying(ptype)
                            if letter is None and enum_info is not None:letter=enum_info[0]
                            if letter not in ('i','j','f','d','r'):return None
                            slot=stack_slots.get(arg_address);width=byref_storage_width(ptype,letter)
                            expected_ref=reference_type_info(ptype) if letter=='r' else None
                            if slot is None:
                                if not stack_range_zeroed(arg_address,width):return None
                                relative=arg_address-initial_stack_pointer if initial_stack_pointer is not None else -1
                                suffix=('p%d'%relative) if relative>=0 else ('m%d'%-relative)
                                slot={'name':'__wasmSlot_'+suffix,'store_op':None,
                                    'wasm_type':wasm_valtype(letter),'cs_type':pname,'width':width,
                                    'is_ref':letter=='r','type_index':expected_ref[1] if expected_ref else None,
                                    'type_tuple':ptype if letter=='r' else None,'value':None,'lanes':None}
                                stack_slots[arg_address]=slot
                            elif slot['width']<width:return None
                            zero_value=('null' if letter=='r' else
                                ('false' if pname in ('bool','System.Boolean') else
                                 {'i':'0','j':'0L','f':'0.0f','d':'0.0d'}.get(letter)))
                            if slot['cs_type']!=pname or slot['is_ref']!=(letter=='r'):
                                if slot['value']!='0' and slot['value'] is not None:return None
                                if slot['value']=='0':
                                    old_line=slot['name']+' = 0;';new_line=slot['name']+' = '+zero_value+';'
                                    statements[:]=[new_line if line==old_line else line for line in statements]
                                    slot['value']=zero_value
                                slot['cs_type']=pname;slot['wasm_type']=wasm_valtype(letter)
                                slot['store_op']={'i':0x36,'j':0x37,'f':0x38,'d':0x39,'r':0x36}[letter]
                                slot['is_ref']=letter=='r'
                                slot['type_index']=expected_ref[1] if expected_ref else None
                                slot['type_tuple']=ptype if letter=='r' else None
                            elif letter=='r' and slot.get('type_tuple') is not None and not expression_assignable_type(slot['type_tuple'],ptype):return None
                            if letter=='r':
                                reference_exprs.add(slot['name'])
                                if expected_ref is not None and expected_ref[1] is not None:
                                    reference_type_by_expr[slot['name']]=expected_ref[1]
                                reference_type_tuple_by_expr[slot['name']]=ptype
                            elif pname in ('bool','System.Boolean'):bool_exprs.add(slot['name'])
                            rendered_args.append('ref '+slot['name']);continue
                        if arg[1]!=wasm_param:return None
                        if param_struct is not None:
                            arg_address=stack_address_by_expr.get(arg[0])
                            arg_struct=stack_structs.get(arg_address) if arg_address is not None else None
                            if arg_struct is None:
                                arg_struct=recover_stack_struct(arg_address,ptype)
                            if (arg[1]!=0x7f or wasm_param!=0x7f or arg_struct is None or
                                    self.il._closed_type_key(arg_struct['type'])!=self.il._closed_type_key(ptype)):
                                return None
                            arg_struct['used']=True
                            rendered_args.append(arg_struct['expr'])
                            continue
                        letter=managed_type(ptype)
                        if letter is None or arg[1]!=wasm_param or wasm_param!=wasm_valtype(letter):return None
                        value=arg[0]
                        if value in pending_virtual_values:
                            resolved=resolve_pending_virtual(value,ptype)
                            if resolved is None:return None
                            value,ptype=resolved
                            pname=self.il.type_name(ptype)
                            letter=managed_type(ptype)
                            if letter is None or wasm_param!=wasm_valtype(letter):return None
                        if letter=='r':
                            if value=='0':
                                value='null'
                            elif value not in reference_exprs:
                                return None
                            expected_info=reference_type_info(ptype)
                            expected_td=expected_info[1] if expected_info is not None else None
                            if expected_td is not None and value!='null' and not expression_assignable_to(value,ptype):
                                return None
                            rendered_args.append(value)
                            continue
                        if pname in ('bool','System.Boolean') and value not in bool_exprs and value not in ('true','false'):
                            value='(%s != 0)'%value
                        elif pname in ('byte','System.Byte','sbyte','System.SByte','short','System.Int16','ushort','System.UInt16','char','System.Char','uint','System.UInt32','ulong','System.UInt64'):
                            cast={'System.Byte':'byte','System.SByte':'sbyte','System.Int16':'short','System.UInt16':'ushort','System.Char':'char','System.UInt32':'uint','System.UInt64':'ulong'}.get(pname,pname)
                            value='(%s)(%s)'%(cast,value)
                        rendered_args.append(value)
                    from il2cpp.names import safe_ident
                    call_name=safe_ident(callee.name)
                    if not callee.is_static:
                        if call_receiver=='this' and callee.declaring!=typedef.index:
                            call_name='base.'+call_name
                        else:
                            call_name=call_receiver+'.'+call_name
                    elif callee.declaring!=typedef.index:
                        owner_name=self.il.type_name((callee.declaring, 0x12 << 16))
                        call_name=owner_name+'.'+call_name
                    accessor_kind=None
                    property_name=None
                    if callee.name.startswith(('get_','set_')):
                        owner_td=self.il.meta.typedefs[callee.declaring]
                        rel=callee.index-owner_td.method_start
                        for property_index in range(owner_td.property_start,owner_td.property_start+owner_td.property_count):
                            if not 0<=property_index<len(self.il.meta.properties):continue
                            property_row=self.il.meta.properties[property_index]
                            if property_row[1]==rel:accessor_kind='get'
                            elif property_row[2]==rel:accessor_kind='set'
                            else:continue
                            raw_property=self.il.meta.getstr(property_row[0])
                            if '.' in raw_property:return None
                            property_name=safe_ident(raw_property)
                            break
                        if property_name is None:return None
                    if accessor_kind:
                        base_name=''
                        if not callee.is_static:
                            base_name=call_receiver+'.'
                        elif callee.declaring!=typedef.index:
                            base_name=self.il.type_name((callee.declaring,0x12 << 16))+'.'
                        if accessor_kind=='get':
                            if callee_params:
                                indexer_base=(call_receiver if not callee.is_static else
                                              self.il.type_name((callee.declaring,0x12 << 16)))
                                expression=indexer_base+'['+', '.join(rendered_args)+']'
                            else:
                                expression=base_name+property_name
                            call_exprs.add(expression)
                            if callee_result_name in ('bool','System.Boolean'):bool_exprs.add(expression)
                            if callee_kind=='r':
                                reference_exprs.add(expression)
                                ref_info=reference_type_info(callee_type)
                                if ref_info is not None and ref_info[1] is not None:
                                    reference_type_by_expr[expression]=ref_info[1]
                                reference_type_tuple_by_expr[expression]=callee_type
                            if callee_struct is not None:
                                if sret_destination_expr is not None:
                                    emit('%s = %s;'%(sret_destination_expr,expression))
                                    continue
                                record={'expr':expression,'type':callee_type,'td':callee_struct['td'],
                                        'size':callee_struct['size'],'used':False}
                                stack_structs[sret_address]=record
                                struct_call_records.append(record)
                                continue
                            stack.append((expression,{'i':0x7f,'j':0x7e,'f':0x7d,'d':0x7c}[callee_letter]))
                        else:
                            if not rendered_args:return None
                            indices=rendered_args[:-1]
                            indexer_base=(call_receiver if not callee.is_static else
                                          self.il.type_name((callee.declaring,0x12 << 16)))
                            lhs=(indexer_base+'['+', '.join(indices)+']') if indices else base_name+property_name
                            emit('%s = %s;'%(lhs,rendered_args[-1]))
                    else:
                        expression='%s(%s)'%(call_name, ', '.join(rendered_args))
                        if callee_letter=='v':emit(expression+';')
                        else:
                            call_exprs.add(expression)
                            if callee_result_name in ('bool','System.Boolean'):bool_exprs.add(expression)
                            if callee_kind=='r':
                                reference_exprs.add(expression)
                                ref_info=reference_type_info(callee_type)
                                if ref_info is not None and ref_info[1] is not None:
                                    reference_type_by_expr[expression]=ref_info[1]
                                reference_type_tuple_by_expr[expression]=callee_type
                            if callee_struct is not None:
                                if sret_destination_expr is not None:
                                    emit('%s = %s;'%(sret_destination_expr,expression))
                                    continue
                                record={'expr':expression,'type':callee_type,'td':callee_struct['td'],
                                        'size':callee_struct['size'],'used':False}
                                stack_structs[sret_address]=record
                                struct_call_records.append(record)
                                continue
                            stack.append((expression,{'i':0x7f,'j':0x7e,'f':0x7d,'d':0x7c}[callee_letter]))
                elif op == 0x1b:
                    if len(stack)<3:return None
                    condition,condition_type=stack.pop()
                    right,right_type=stack.pop();left,left_type=stack.pop()
                    if condition_type!=0x7f or left_type!=right_type:return None
                    test=wasm_condition(condition)
                    if left in reference_exprs or right in reference_exprs or left=='0' or right=='0':
                        if left!='0' and left not in reference_exprs:return None
                        if right!='0' and right not in reference_exprs:return None
                        if left!='0' and right!='0' and reference_type_tuple_by_expr.get(left)!=reference_type_tuple_by_expr.get(right):return None
                        lvalue='null' if left=='0' else left
                        rvalue='null' if right=='0' else right
                        expression='(%s ? %s : %s)'%(test,lvalue,rvalue)
                        source=left if left!='0' else right
                        if source in reference_type_by_expr:
                            reference_type_by_expr[expression]=reference_type_by_expr[source]
                        if source!='0':
                            reference_exprs.add(expression)
                            reference_type_tuple_by_expr[expression]=reference_type_tuple_by_expr.get(source)
                    else:
                        expression='(%s ? %s : %s)'%(test,left,right)
                        if left in bool_exprs and right in bool_exprs:bool_exprs.add(expression)
                    left_string_slot=wasm_string_slot_value(left)
                    right_string_slot=wasm_string_slot_value(right)
                    if left_string_slot is not None and right_string_slot is not None:
                        wasm_string_slot_by_expr[expression]='(%s ? %s : %s)'%(
                            test,left_string_slot,right_string_slot)
                    if left in call_exprs or right in call_exprs:call_exprs.add(expression)
                    stack.append((expression,left_type))
                elif op == 0x1a:
                    if not stack: return None
                    dropped=stack.pop()
                    if dropped[0] in call_exprs:emit(dropped[0]+';')
                elif op in (0x45,0x50):
                    if not stack: return None
                    value,typ=stack.pop()
                    if typ != (0x7f if op==0x45 else 0x7e): return None
                    if value=='this': expr='false'
                    elif value in reference_exprs: expr='(%s == null)' % value
                    elif value in bool_exprs: expr='(!%s)' % value
                    else: expr='(%s == 0)' % value
                    boolean_value_exprs.add(expr)
                    stack.append((expr,0x7f))
                elif op in (0x8b,0x8c,0x8d,0x8e,0x8f,0x90,0x91,
                            0x99,0x9a,0x9b,0x9c,0x9d,0x9e,0x9f):
                    if not stack:return None
                    value,typ=stack.pop()
                    is64=op>=0x99;expected_type=0x7c if is64 else 0x7d
                    if typ!=expected_type:return None
                    if op in (0x8b,0x99):expression='global::System.Math.Abs(%s)'%value
                    elif op in (0x8c,0x9a):expression='(-%s)'%value
                    else:
                        operation={0x8d:'Ceiling',0x8e:'Floor',0x8f:'Truncate',
                                   0x90:'Round',0x91:'Sqrt',0x9b:'Ceiling',
                                   0x9c:'Floor',0x9d:'Truncate',0x9e:'Round',0x9f:'Sqrt'}[op]
                        expression='global::System.Math.%s(%s)'%(operation,value)
                        if not is64:expression='(float)(%s)'%expression
                    stack.append((expression,typ))
                elif op in binary_ops:
                    if len(stack)<2:return None
                    rhs,rt=stack.pop();lhs,lt=stack.pop();operator,need=binary_ops[op]
                    if lt!=need or rt!=need:return None
                    stack_result=None
                    class_ptr_result=None
                    sret_ptr_result=None
                    array_pointer_result=None
                    managed_pointer_result=None
                    if need==0x7f and op in (0x6a,0x6b):
                        left_addr=stack_address_by_expr.get(lhs)
                        right_addr=stack_address_by_expr.get(rhs)
                        left_const=literal_int(lhs)
                        right_const=literal_int(rhs)
                        if left_addr is not None and right_const is not None:
                            stack_result=left_addr+(right_const if op==0x6a else -right_const)
                        elif op==0x6a and right_addr is not None and left_const is not None:
                            stack_result=right_addr+left_const
                        left_sret=managed_struct_pointer_by_expr.get(lhs)
                        right_sret=managed_struct_pointer_by_expr.get(rhs)
                        if left_sret is not None and right_const is not None:
                            sret_ptr_result=(left_sret[0],left_sret[1],
                                left_sret[2]+(right_const if op==0x6a else -right_const),left_sret[3])
                        elif op==0x6a and right_sret is not None and left_const is not None:
                            sret_ptr_result=(right_sret[0],right_sret[1],right_sret[2]+left_const,right_sret[3])
                        left_class=wasm_class_ptr_by_expr.get(lhs)
                        right_class=wasm_class_ptr_by_expr.get(rhs)
                        if left_class is not None and right_const is not None:
                            class_ptr_result=(left_class[0],left_class[1]+(right_const if op==0x6a else -right_const))
                        elif op==0x6a and right_class is not None and left_const is not None:
                            class_ptr_result=(right_class[0],right_class[1]+left_const)
                        if op==0x6a:
                            scaled_candidates=((lhs,rhs),(rhs,lhs))
                            for array_candidate,scaled_candidate in scaled_candidates:
                                scaled=wasm_array_scaled_index_by_expr.get(scaled_candidate)
                                array_tuple=reference_type_tuple_by_expr.get(array_candidate)
                                if scaled is None or array_tuple is None or self.il._type_enum(array_tuple)!=0x1d:
                                    continue
                                element_type=self.il.type_from_ptr(array_tuple[0])
                                element_info=value_type_info(element_type)
                                element_kind=managed_type(element_type)
                                element_name=self.il.type_name(element_type) if element_type else ''
                                element_size=(element_info['size'] if element_info is not None else
                                    {'bool':1,'System.Boolean':1,'byte':1,'System.Byte':1,
                                     'sbyte':1,'System.SByte':1,'short':2,'System.Int16':2,
                                     'ushort':2,'System.UInt16':2,'char':2,'System.Char':2,
                                     'long':8,'System.Int64':8,'ulong':8,'System.UInt64':8,
                                     'double':8,'System.Double':8}.get(element_name,
                                     4 if element_kind in ('i','r','f') else None))
                                if element_size is None or element_size!=scaled[1]:continue
                                array_pointer_result=(array_candidate,scaled[0],element_type,
                                                      element_size,0)
                                break
                        if array_pointer_result is None:
                            pointer_offsets=(((lhs,rhs,1),(rhs,lhs,-1)) if op==0x6a
                                             else ((lhs,rhs,1),))
                            for pointer_candidate,offset_candidate,sign in pointer_offsets:
                                pointer=wasm_array_element_ptr_by_expr.get(pointer_candidate)
                                pointer_offset=literal_int(offset_candidate)
                                if pointer is not None and pointer_offset is not None:
                                    if sign<0:pointer_offset=-pointer_offset
                                    array_pointer_result=(pointer[0],pointer[1],pointer[2],
                                        pointer[3],pointer[4]+pointer_offset)
                                    break
                                pointer_type=reference_type_tuple_by_expr.get(pointer_candidate)
                                if (pointer_type is not None and
                                        self.il._type_enum(pointer_type)==0x1d and
                                        pointer_offset is not None):
                                    element_type=self.il.type_from_ptr(pointer_type[0])
                                    element_info=value_type_info(element_type)
                                    element_kind=managed_type(element_type)
                                    element_name=self.il.type_name(element_type) if element_type else ''
                                    element_size=(element_info['size'] if element_info is not None else
                                        {'bool':1,'System.Boolean':1,'byte':1,'System.Byte':1,
                                         'sbyte':1,'System.SByte':1,'short':2,'System.Int16':2,
                                         'ushort':2,'System.UInt16':2,'char':2,'System.Char':2,
                                         'long':8,'System.Int64':8,'ulong':8,'System.UInt64':8,
                                         'double':8,'System.Double':8}.get(element_name,
                                         4 if element_kind in ('i','r','f') else None))
                                    if element_size is None:continue
                                    if sign<0:pointer_offset=-pointer_offset
                                    array_pointer_result=(pointer_candidate,'0',element_type,
                                        element_size,pointer_offset)
                                    break
                                pointer_offset=literal_int(offset_candidate)
                                if pointer_offset is None:continue
                                if sign<0:pointer_offset=-pointer_offset
                                owner_tuple=reference_type_tuple_by_expr.get(pointer_candidate)
                                owner_type=reference_type_by_expr.get(pointer_candidate)
                                if owner_type is None:
                                    owner_info=reference_type_info(owner_tuple)
                                    if owner_info is not None:owner_type=owner_info[1]
                                if owner_type is None:continue
                                managed_pointer_result=(pointer_candidate,pointer_offset)
                                break
                    if op in (0x96,0x97,0xa6,0xa7):
                        expression='global::System.Math.%s(%s, %s)'%('Min' if op in (0x96,0xa6) else 'Max',lhs,rhs)
                        expr=expression
                    elif op in (0x98,0xa8):
                        expr=wasm_copysign(lhs,rhs,op==0xa8)
                    elif sret_ptr_result is not None:
                        expr='(%s %s %s)'%(lhs,operator,rhs)
                        managed_struct_pointer_by_expr[expr]=sret_ptr_result
                    elif class_ptr_result is not None:
                        expr='(%s %s %s)'%(lhs,operator,rhs)
                        wasm_class_ptr_by_expr[expr]=class_ptr_result
                    elif array_pointer_result is not None:
                        expr='__wasmArrayPtr%d'%at
                        wasm_array_element_ptr_by_expr[expr]=array_pointer_result
                    elif managed_pointer_result is not None:
                        expr='__wasmManagedPtr%d'%at
                        wasm_managed_pointer_by_expr[expr]=managed_pointer_result
                    elif stack_result is not None:
                        expr=stack_address(stack_result)
                    elif lhs in wasm_managed_pointer_by_expr or rhs in wasm_managed_pointer_by_expr:
                        return None
                    elif need==0x7f and (lhs=='this' or rhs=='this' or lhs in reference_exprs or rhs in reference_exprs):
                        if op not in (0x46,0x47):return None
                        ref=lhs if lhs=='this' or lhs in reference_exprs else rhs
                        other=rhs if ref==lhs else lhs
                        if other!='0':return None
                        expr=('false' if op==0x46 else 'true') if ref=='this' else ('(%s == null)'%ref if op==0x46 else '(%s != null)'%ref)
                    elif op in (0x49,0x4b,0x4d,0x4f,0x54,0x56,0x58,0x5a):
                        cast='ulong' if op>=0x54 else 'uint'
                        expr='((%s)(%s) %s (%s)(%s))'%(cast,lhs,operator,cast,rhs)
                    else:expr='(%s %s %s)'%(lhs,operator,rhs)
                    if op in (0x74,0x86):
                        shift=literal_int(rhs)
                        if shift is not None and 0<=shift<=8:
                            wasm_array_scaled_index_by_expr[expr]=(lhs,1<<shift)
                    if op in range(0x46,0x67):boolean_value_exprs.add(expr)
                    stack.append((expr,0x7f if op in range(0x46,0x67) else need))
                elif op in (0x6d,0x6e,0x6f,0x70,0x7f,0x80,0x81,0x82):
                    if len(stack)<2:return None
                    rhs,rt=stack.pop();lhs,lt=stack.pop();is64=op>=0x7f
                    if lt!=(0x7e if is64 else 0x7f) or rt!=lt:return None
                    unsigned=op in (0x6e,0x70,0x80,0x82)
                    operator='/' if op in (0x6d,0x6e,0x7f,0x80) else '%'
                    if unsigned:
                        cast='ulong' if is64 else 'uint';
                        expr='((%s)(((%s)%s) %s ((%s)%s)))'%(type_names[lt],cast,lhs,operator,cast,rhs)
                    else: expr='(%s %s %s)'%(lhs,operator,rhs)
                    stack.append((expr,lt))
                elif op in (0xa7,0xa8,0xa9,0xaa,0xab,0xac,0xad,0xae,0xaf,0xb0,0xb1,
                            0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xbb,
                            0xbc,0xbd,0xbe,0xbf,
                            0xc0,0xc1,0xc2,0xc3,0xc4):
                    if not stack:return None
                    value,typ=stack.pop()
                    if op==0xa7 and typ==0x7e: stack.append(('(int)(%s)'%value,0x7f))
                    elif op in (0xac,0xad) and typ==0x7f:
                        if op==0xac:expression='(long)(%s)'%value
                        else:expression='(ulong)unchecked((uint)(%s))'%value
                        stack.append((expression,0x7e))
                    elif op in (0xa8,0xa9,0xaa,0xab,0xae,0xaf,0xb0,0xb1):
                        conversion={
                            0xa8:(0x7d,0x7f,'checked((int)(%s))'),
                            0xa9:(0x7d,0x7f,'checked((uint)(%s))'),
                            0xaa:(0x7c,0x7f,'checked((int)(%s))'),
                            0xab:(0x7c,0x7f,'checked((uint)(%s))'),
                            0xae:(0x7d,0x7e,'checked((long)(%s))'),
                            0xaf:(0x7d,0x7e,'checked((ulong)(%s))'),
                            0xb0:(0x7c,0x7e,'checked((long)(%s))'),
                            0xb1:(0x7c,0x7e,'checked((ulong)(%s))')}[op]
                        if typ!=conversion[0]:return None
                        stack.append((conversion[2]%value,conversion[1]))
                    elif op in (0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xbb):
                        conversion={
                            0xb2:(0x7f,0x7d,'(float)(%s)'),
                            0xb3:(0x7f,0x7d,'(float)unchecked((uint)(%s))'),
                            0xb4:(0x7e,0x7d,'(float)(long)(%s)'),
                            0xb5:(0x7e,0x7d,'(float)unchecked((ulong)(%s))'),
                            0xb6:(0x7c,0x7d,'(float)(%s)'),
                            0xb7:(0x7f,0x7c,'(double)(%s)'),
                            0xb8:(0x7f,0x7c,'(double)unchecked((uint)(%s))'),
                            0xb9:(0x7e,0x7c,'(double)(long)(%s)'),
                            0xba:(0x7e,0x7c,'(double)unchecked((ulong)(%s))'),
                            0xbb:(0x7d,0x7c,'(double)(%s)')}[op]
                        if typ!=conversion[0]:return None
                        stack.append((conversion[2]%value,conversion[1]))
                    elif op==0xbc and typ==0x7d:
                        expression='global::System.BitConverter.ToInt32(global::System.BitConverter.GetBytes(%s), 0)'%value
                        stack.append((expression,0x7f))
                    elif op==0xbd and typ==0x7c:
                        expression='global::System.BitConverter.ToInt64(global::System.BitConverter.GetBytes(%s), 0)'%value
                        stack.append((expression,0x7e))
                    elif op==0xbe and typ==0x7f:
                        expression='global::System.BitConverter.ToSingle(global::System.BitConverter.GetBytes(%s), 0)'%value
                        stack.append((expression,0x7d))
                    elif op==0xbf and typ==0x7e:
                        expression='global::System.BitConverter.ToDouble(global::System.BitConverter.GetBytes(%s), 0)'%value
                        stack.append((expression,0x7c))
                    elif op in (0xc0,0xc1) and typ==0x7f:
                        cast='sbyte' if op==0xc0 else 'short';stack.append(('(%s)(%s)'%(cast,value),0x7f))
                    elif op in (0xc2,0xc3,0xc4) and typ==0x7e:
                        cast={0xc2:'sbyte',0xc3:'short',0xc4:'int'}[op];stack.append(('(%s)(%s)'%(cast,value),0x7e))
                    else:return None
                elif op == 0x0f:
                    mark_current_if_terminated()
                    if result_wasm == 'v':
                        emit(function_return_statement)
                    elif stack:
                        value,typ=stack.pop()
                        want={'i':0x7f,'j':0x7e,'f':0x7d,'d':0x7c}[result_wasm]
                        if typ != want:return None
                        if result_reference and value not in reference_exprs and value != '0': return None
                        if value == '0' and result_reference: value='null'
                        if result_name in ('System.Boolean','bool') and value not in bool_exprs and value not in ('true','false'):
                            value='(%s != 0)'%value
                        emit('return %s;'%value)
                    else:return None
                    if pos < end and data[pos] != 0x0b:return None
                else:
                    return None
            if control:return None
            if result_wasm != 'v' and used_control_flow:
                # A common WASM merge can leave the method result on the stack.
                # Supply the shared epilogue return only when that value is present;
                # branches that emitted a bare return still need a richer phi model.
                if not stack or any(line.strip().endswith('return;') for line in statements):
                    return None
            if result_wasm != 'v' and (used_control_flow or
                    not any(line.strip().startswith('return ') for line in statements)):
                if not stack:return None
                value,typ=stack.pop(); want={'i':0x7f,'j':0x7e,'f':0x7d,'d':0x7c}[result_wasm]
                if typ!=want:return None
                if result_reference and value not in reference_exprs and value != '0': return None
                if value == '0' and result_reference:value='null'
                if result_name in ('System.Boolean','bool') and value not in bool_exprs and value not in ('true','false'):value='(%s != 0)'%value
                emit('return %s;'%value)
            elif result_wasm == 'v' and stack:
                return None
            if result_struct is not None:emit('return __wasmReturn;')
            for record in struct_call_records:
                if not record['used']:emit(record['expr']+';')
            declarations=[]
            if result_struct is not None:
                declarations.append('%s __wasmReturn = default(%s);' % (result_name,result_name))
            for index in wasm_param_local_indices:
                local_type=local_cs_types.get(index,type_names[params[index]])
                declarations.append('%s __wasmParamLocal%d = default(%s);' %
                                   (local_type,index,local_type))
            for index,alias in sorted(reused_param_locals.items()):
                local_type=local_cs_types.get(index,type_names[params[index]])
                declarations.append('%s %s = default(%s);' %
                                   (local_type,alias,local_type))
            for alias,local_type in extra_local_decls.items():
                declarations.append('%s %s = default(%s);' %
                                   (local_type,alias,local_type))
            for slot in stack_slots.values():
                declarations.append('%s %s = default(%s);' %
                                   (slot['cs_type'],slot['name'],slot['cs_type']))
            for index,valtype in enumerate(function.locals):
                if local_exprs[wasm_local_base+index][0] in stack_pointer_locals:
                    continue
                local_type=local_cs_types.get(wasm_local_base+index,type_names[valtype])
                default_value='null' if local_type not in type_names.values() else 'default(%s)'%local_type
                declarations.append('%s __wasmLocal%d = %s;' % (local_type,index,default_value))
            return declarations + statements
        except (IndexError, ValueError, struct.error):
            return None

    def _lift_value_accessor(self, method, typedef):
        """Recover exact whole-struct auto-property copies in WASM bodies."""
        if method.is_static or not (method.name.startswith('get_') or method.name.startswith('set_')):
            return None
        owner=typedef
        relative=method.index-owner.method_start
        accessor='get' if method.name.startswith('get_') else 'set'
        property_rows=[]
        for prop_index in range(owner.property_start,owner.property_start+owner.property_count):
            if not 0<=prop_index<len(self.il.meta.properties):continue
            row=self.il.meta.properties[prop_index]
            if row[1 if accessor=='get' else 2]==relative:
                property_rows.append(row)
        if len(property_rows)!=1:return None
        function=self.bin.functions.get(method.addr)
        if function is None or function.type_index>=len(self.bin.types):return None
        params,results=self.bin.types[function.type_index]
        method_params=self.il.meta.method_params(method)
        if results or len(params)!=3 or tuple(params)!=(0x7f,0x7f,0x7f):return None
        if accessor=='get':
            if method_params:return None
            value_type=self.il.types[method.return_type] if 0<=method.return_type<len(self.il.types) else None
        else:
            if len(method_params)!=1:return None
            value_type=self.il.types[method_params[0].type] if 0<=method_params[0].type<len(self.il.types) else None
            return_type=self.il.types[method.return_type] if 0<=method.return_type<len(self.il.types) else None
            if self.il.type_name(return_type)!='void':return None
        value_td=self.il.td_of_ty(value_type)
        if value_td is None or not self.il.meta.typedefs[value_td].is_valuetype:return None
        size=self.il.type_sizes[value_td] if 0<=value_td<len(self.il.type_sizes) else None
        if not isinstance(size,int) or size<=0 or size>256:return None
        chunks=[]
        left=size; offset=0
        while left:
            if left>=8:width,load_op,store_op=8,0x29,0x37
            elif left>=4:width,load_op,store_op=4,0x28,0x36
            elif left>=2:width,load_op,store_op=2,0x2f,0x3b
            else:width,load_op,store_op=1,0x2d,0x3a
            chunks.append((offset,width,load_op,store_op));offset+=width;left-=width
        data=self.bin.data;pos=function.body_offset;end=function.body_end
        decoded=[]
        try:
            while pos<end:
                op=data[pos];pos+=1
                if op==0x20:
                    index,pos=_uleb(data,pos,end);decoded.append(('local.get',index))
                elif op in (0x28,0x29,0x2f,0x2d):
                    align,pos=_uleb(data,pos,end);imm,pos=_uleb(data,pos,end);decoded.append(('load',op,imm))
                elif op in (0x36,0x37,0x3b,0x3a):
                    align,pos=_uleb(data,pos,end);imm,pos=_uleb(data,pos,end);decoded.append(('store',op,imm))
                elif op==0x0b:
                    decoded.append(('end',));
                    if pos!=end:return None
                    break
                else:return None
            if not decoded or decoded[-1]!=('end',):return None
        except (IndexError,ValueError):
            return None
        field_offset=None
        for chunk_offset,width,load_op,store_op in chunks:
            if accessor=='get':
                expected=(('local.get',0),('local.get',1),('load',load_op,0),('store',store_op,chunk_offset))
            else:
                expected=(('local.get',0),('local.get',1),('load',load_op,chunk_offset),('store',store_op,0))
            # Exact sequence is checked against decoded instruction groups below.
            if len(decoded)<4*(len(chunks))+1:return None
        groups=[tuple(decoded[i:i+4]) for i in range(0,len(decoded)-1,4)]
        if len(groups)!=len(chunks):return None
        for chunk_index,(chunk_offset,width,load_op,store_op) in enumerate(chunks):
            group=groups[chunk_index]
            if len(group)!=4 or group[0]!=('local.get',0) or group[1]!=('local.get',1):return None
            if accessor=='get':
                if group[2][0:2]!=('load',load_op) or group[3]!=('store',store_op,chunk_offset):return None
                observed=group[2][2]-chunk_offset
            else:
                if group[2]!=('load',load_op,chunk_offset) or group[3][0:2]!=('store',store_op):return None
                observed=group[3][2]-chunk_offset
            if observed<0:return None
            if field_offset is None:field_offset=observed
            elif field_offset!=observed:return None
        field_matches=[]
        offsets=self.il.field_offsets[owner.index] if owner.index<len(self.il.field_offsets) else None
        if offsets is None:return None
        for field_index,field_offset_value in enumerate(offsets):
            absolute=owner.field_start+field_index
            if absolute>=len(self.il.meta.fields) or self.il.field_static(absolute):continue
            field=self.il.meta.fields[absolute]
            field_type=self.il.types[field.type] if 0<=field.type<len(self.il.types) else None
            requested_type=value_type
            if field_type is None or self.il._closed_type_key(field_type)!=self.il._closed_type_key(requested_type):continue
            if field_offset_value==field_offset:field_matches.append((absolute,field))
        if len(field_matches)!=1:return None
        absolute,field=field_matches[0]
        from il2cpp.csharp import source_field_name
        from il2cpp.names import safe_ident,sanitize
        field_name=safe_ident(sanitize(source_field_name(self.il,absolute)))
        if accessor=='get':return ['return this.%s;'%field_name]
        from il2cpp.names import safe_ident
        param_name=safe_ident(method_params[0].name)
        return ['this.%s = %s;'%(field_name,param_name)]

    def lift(self, method, typedef):
        function_index = method.addr
        if function_index not in self.bin.functions:
            self.missing_bodies += 1
            return ['throw new global::System.NotImplementedException("WASM function body is missing.");']
        aggregate = self._lift_value_accessor(method, typedef)
        if aggregate is not None:
            self.semantic_lifted += 1
            return aggregate
        linear = self._linear_lift(method, function_index, typedef)
        if linear is not None:
            self.semantic_lifted += 1
            return linear
        trivial = self._trivial_return(method, function_index)
        if trivial is not None:
            self.semantic_lifted += 1
            return trivial
        self.listing_fallbacks += 1
        out = ['// WebAssembly function index: %d' % function_index,
               '// Decoded WASM instruction listing; this is not reconstructed C# logic.']
        out.extend(self._disassemble(function_index))
        out.append('throw new global::System.NotImplementedException("WASM instruction listing is preserved above; semantic lifting is pending.");')
        return out


class UnityWebData:
    """Reader for Unity's UnityWebData1.0 archive, including gzip wrappers."""

    MAGIC = b'UnityWebData1.0\x00'

    def __init__(self, data):
        if data[:2] == b'\x1f\x8b':
            data = gzip.decompress(data)
        if not data.startswith(self.MAGIC):
            raise WasmFormatError('not a UnityWebData archive')
        self.data = data
        pos = len(self.MAGIC)
        header_end, pos = _uleb_fixed_u32(data, pos)
        if header_end < pos or header_end > len(data):
            raise WasmFormatError('invalid UnityWebData header size')
        self.files = {}
        while pos < header_end:
            if pos + 12 > header_end:
                raise WasmFormatError('truncated UnityWebData file entry')
            offset, size, name_len = struct.unpack_from('<III', data, pos)
            pos += 12
            stop = pos + name_len
            if stop > header_end or offset + size > len(data):
                raise WasmFormatError('UnityWebData file entry is out of bounds')
            name = data[pos:stop].decode('utf-8', 'replace').replace('\\', '/')
            pos = stop
            self.files[name] = (offset, size)

    def read(self, name):
        item = self.files.get(name)
        if item is None:
            return None
        offset, size = item
        return self.data[offset:offset + size]


def _uleb_fixed_u32(data, pos):
    if pos + 4 > len(data):
        raise WasmFormatError('truncated UnityWebData header size')
    return struct.unpack_from('<I', data, pos)[0], pos + 4
