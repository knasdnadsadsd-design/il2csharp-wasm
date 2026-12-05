# il2csharp-wasm

**il2csharp-wasm** is a WebAssembly-aware fork of [il2csharp](https://github.com/mynamescrax/il2csharp), an IL2CPP-to-C# decompiler. It is intended for Unity IL2CPP games built for WebGL, while retaining the original project's native-binary support.

The goal is to recover C# declarations and method bodies from IL2CPP metadata and the compiled game binary. This is a reverse-engineering/decompilation project: output is best-effort reconstruction, not the original source and not guaranteed to compile or behave identically.

## Current WASM status

The WebAssembly path has its own parser and conservative C# lifter in `il2cpp/wasm.py`. It reads WASM sections, maps function/type indices, reconstructs linear memory, resolves IL2CPP codegen modules and metadata methods, and attempts to lift method bodies.

The latest detailed WASM checkpoint recorded in `docs/todo.md` is **2026-11-27**:

| Measurement | Recorded result |
|---|---:|
| Candidate method rows | 5,597 |
| Semantic C# bodies | 3,443 |
| Instruction-listing fallback bodies | 2,154 |
| Missing bodies | 0 |
| Assembly-CSharp build: lifted methods | 5,585 |
| Failed bodies / structured fallbacks / emission failures | 0 / 0 / 0 |

These are checkpoint measurements, not a claim that every method was semantically reconstructed. Listing fallbacks preserve useful method information but are **not** equivalent to recovered C# logic. The project documentation records unresolved direct-call cases where a unique target cannot yet be proven; the lifter should decline rather than guess.

The repository also contains continued native x64 work. Recent commit notes record identifier handling for obfuscated Unicode names, single-image parallel emission, and validation on a separate x64 fixture. Those results do not by themselves validate the WASM output. See [docs/todo.md](docs/todo.md) for the current work log and evidence.

## Quick start

Requires Python 3.9+ and the dependencies in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python il2csharp.py <game-folder-or-metadata-or-binary> -o <output-folder>
```

The CLI searches a game folder for the required metadata and binary. For a Unity WebGL build, point it at the folder containing the WebGL build files, or provide the paths explicitly:

```bash
python il2csharp.py <game-folder> --only Assembly-CSharp -o out
```

Explicit file paths are supported:

```bash
python il2csharp.py --metadata <global-metadata.dat> --binary <game.wasm> -o out
```

For WebGL builds using Unity's `.data.unityweb` and `.wasm.unityweb` files, the CLI can discover the WASM file and read `global-metadata.dat` from the Unity data archive when the standard metadata file is not present separately. If a build uses renamed or custom-packed files, pass the extracted metadata and binary with `--metadata` and `--binary`.

Run `python il2csharp.py --help` for all options.

## Useful options

| Option | Description |
|---|---|
| `--only Assembly-CSharp` | Filter assemblies by name (substring match) |
| `--types NAME` | Filter by full type-name substring |
| `--decls-only` | Emit declarations without lifting method bodies |
| `--probe` | Print registration/module diagnostics |
| `--strict` | Return nonzero when body lifting falls back or a backend is missing |
| `--asm` | Include native/WASM instruction comments where supported |
| `--workers N` | Parallel assembly emission for supported native builds; WASM emission runs serially |
| `--json` / `--manifest FILE` | Print or save a build summary |

## Output

The output folder contains C# files organized by assembly and namespace, along with metadata maps:

```text
out/
  Assembly-CSharp/
    SomeType.cs
    ...
  script.json
  stringliteral.json
```

Each type file contains recovered declarations and, when enabled and available, lifted method bodies. Generated output may contain conservative fallbacks, unknown values, or native instruction listings where semantic recovery is not yet possible.

## Architecture

The project combines a shared IL2CPP metadata frontend and emitter with binary-specific code paths.

- **Metadata frontend** reads IL2CPP metadata tables and assigns methods to images.
- **Native binary path** supports PE32+ x64 `GameAssembly.dll` and basic ELF64 `libil2cpp.so` analysis.
- **WebAssembly path** parses WASM modules, imports, memories, tables, globals, exports, element segments, code and data sections; reconstructs linear memory and resolves IL2CPP registration data.
- **WASM lifter** performs conservative symbolic lifting of supported WebAssembly instructions into C#-like expressions and statements.
- **Decompiler/emitter** writes type declarations, method bodies, project-related files and JSON maps.

Implementation details are in [`il2cpp/wasm.py`](il2cpp/wasm.py), [`il2cpp/runtime/types.py`](il2cpp/runtime/types.py), and [`il2cpp/cli.py`](il2cpp/cli.py).

## Testing

Portable tests:

```bash
python -m pytest -q -m "not game"
```

Fixture-backed tests require the local game fixtures used by the tests:

```bash
python -m pytest -q
```

Game data and generated output are local-only and should not be committed. Test counts and fixture results vary by checkpoint; consult the test output and [docs/todo.md](docs/todo.md) rather than treating historical counts in this README as current CI results.

## Limitations

- WASM semantic lifting is incomplete. Some methods are emitted as instruction listings or conservative fallbacks.
- A zero-failure emission count does not mean every method's behavior was reconstructed.
- Ambiguous method identities, unresolved ABI details, and unsupported instruction patterns should remain explicit fallbacks rather than guessed source.
- Native x64 and WebAssembly paths have different validation fixtures; success on one target does not establish correctness on the other.
- Mach-O and 32-bit binaries are not supported.
- Decompiled output may contain inaccuracies and requires review and testing before use.

## License and game data

See [LICENSE](LICENSE) for the source license. The license does not grant rights to game binaries, metadata, assets, or decompiled output. Do not redistribute proprietary game data or output without permission.

## Project notes

- [docs/todo.md](docs/todo.md) — current work, known issues and validation notes
- [docs/handoff-2026-11-27.md](docs/handoff-2026-11-27.md) — WASM-era handoff and detailed regression context
- [docs/construct-mapping.md](docs/construct-mapping.md) — native construct recovery notes
