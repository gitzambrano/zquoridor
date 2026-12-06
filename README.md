# zQuoridor 4.10

**[Play Zquoridor in your browser](https://gitzambrano.github.io/zquoridor/)**

## What it is

Zquoridor is an engine for two-player Quoridor on the standard 9×9 board with
10 walls per player. It can play through a text protocol, in automated arenas,
or directly in the browser.

## Engine features

- Hybrid PUCT-guided MCTS/MCGS graph search with alpha-beta support for tactical
  and endgame positions. Version 4.10 retains uniform Lazy Expansion + Sparse Policy for both fixed move times
  and all native clocks (1+1, 3+2, 5+3, etc.), with corrected accounting for
  tree preparation and reuse.
- Multi-bucketed value and policy guidance from a compact quantized NNUE
  (`multipath_phase_contact_bucketed:512` with 6 wall-count value heads and 2-layer deep MLPs).
- Persistent tree reuse, transpositions, repetition handling, and opponent-root
  pondering.
- Adaptive long-clock node scaling: volatile roots may expand to 96 nodes/ms with
  a 1.28M-node ceiling; stable/non-volatile roots retain the 32 nodes/ms / 640k budget.
- Fast wall-legality checks and exact pawn-race support when both players have
  no walls.
- UCI-style protocol for external GUIs, benchmarks, and automation.
- Native C++ engine plus the same core compiled to WebAssembly; browser search
  and pondering run in a Web Worker.
- Self-play, teaching, training, quantization, and paired benchmark tools.

## Download and build

Clone the repository, then build the text engine. You need a C++17 compiler
(`g++` or compatible) and Python 3.

```bash
git clone https://github.com/gitzambrano/zquoridor.git
cd zquoridor
chmod +x build/*.sh
./build/build_uci.sh
```

On Windows, install MinGW-w64, put `g++` on `PATH`, then run:

```bat
build\build_uci.bat
```

The executable is written to `bin/zquoridor` (`bin\zquoridor.exe` on Windows).
Build all native tools with `build/build_all.sh` or `build\build_all.bat`.
WebAssembly builds additionally require Emscripten; run `build/build_wasm.sh`
or `build\build_wasm.bat` after activating emsdk.

## NNUE architecture

The production network is `multipath_phase_contact_bucketed:512`. It has 858 sparse inputs, a
512-unit SCReLU accumulator, 6 wall-count value heads with 2-layer MLPs, and a 209-action
policy head. The inputs describe both pawns, wall occupancy, shortest-path and
wall-stock buckets, race margin, game phase, contact features, and inexpensive multi-path
geometry. It is trained with quantization-aware training and evaluated as int8
in the native and WebAssembly engines.

The [architecture lab](experimental/experiments/architecture-lab-v401/README.md)
defines eight experimental networks and one control. Run
`python training/train_nnue.py` to inspect the default plan. The same entry
point prepares the shared mixture and trains selected models through
`--cli-command prepare` and `--cli-command train`. Read the
[data contract](docs/training-data.md) for source quality and target semantics.

## Run and validate

```bash
bin/zquoridor --nnue data/nnue/nnue_weights_int8.bin
```

The UCI-style protocol supports `uci`, `isready`, `ucinewgame`, `position`,
`go movetime <ms>`, clock-based `go`, `ponder [clock] movetime <ms>`, `help`, and
`quit`. Pawn moves use coordinates such as `e2`; walls use `d4h` or `d4v`.

```bash
./build/build_tests.sh
```

Native tests cover rules, search, repetition, time management, self-play I/O,
and NNUE parity. Browser tests live in `gui_web/` and use Playwright.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/` | Engine core: rules, search, NNUE, MCTS/MCGS, DSU, endgames |
| `tools/` | Arenas, self-play, protocol adapters, experiments, benchmarks |
| `training/` | NNUE training and data utilities |
| `build/`, `tests/` | Build scripts and native regression tests |
| `gui_web/` | Browser UI, worker, WASM binding, browser tests |
| `docs/` | Technical status, roadmap, and operational guides |
| `data/` | Production weights and local data assets |

## Release 4.10 — Search-guided policy update

Production preserves the 4.03 unified Lazy+Sparse search, tree reuse, adaptive clocks and pondering. The quantized 858-input/512-hidden NNUE has a newly distilled 209-action policy head; the accumulator and six bucketed value heads are unchanged. Production INT8 SHA-256: `fe8473255fd219fab247b1a7d44be25384a6cfc5daa5c301def49109badb7f2b`.

The retained float32 file still has the previous policy, so do not re-quantize it over production INT8 weights. Browser and native assets must embed the exact same checkpoint. See [4.10 release notes](docs/releases/4.10.md).

On the earlier 4.02 search, 400 paired games scored 54.13% against the prior policy and 65.38% against Claustrophobia CPU, versus 61.13% for the prior policy. This does not prove superiority at 3+2 or 5+3.

[Earlier releases](docs/releases/history.md) cover versions 4.03, 4.02, 4.01, 3.0 and 2.10.

## Documentation

- [Project state and roadmap](docs/plan.md)
- [Engine lab](docs/engine-lab.md)
- [Local teaching tools](docs/local-teaching.md)
- [Script catalog](docs/scripts.md)

## Acknowledgements

- [Claustrophobia](https://github.com/Plaaasma/Claustrophobia)
- [Titanium](https://github.com/titaniummachine1/titanium-engine)

Both projects are valuable public reference engines and external benchmark
opponents for Zquoridor.

## Version 4.10 configuration

Production uses dense edge feature deltas and BFS replay with the 858-input,
512-hidden temporal network. The 4.03 **search baseline** is uniform Lazy+Sparse at both fixed time
and native clocks, with corrected accounting for reroot preparation. The independent
NNUE checkpoint is identified by `data/nnue/release.json` and the SHA-256 of
`data/nnue/nnue_weights_int8.bin`; search version and network checkpoint
must not be conflated. Archived networks and search profiles reside in
`experimental/`; the 768-hidden experiment remains outside production.

## Repository organization and Colab operations

See [repository layout](docs/repository-layout.md) for source roles and
[Colab operations](colab/README.md) for the CLI and browser transports.
All seven accounts use private local identity configuration. Source organization
and privacy checks are available through `tools/audit_repository.py` and
`python -m colab.privacy_check`.

## Training Data & Historical Archive

The secondary Drive holds archived datasets, worker snapshots, checkpoints and provenance. The local migration audit at `docs/[private archive reference]/[private archive reference].md` records which sources were inventoried, uploaded and verified by readback. Verify coverage and SHA-256 for the files you need before retiring a local source. Treat zero-byte shards as unusable until reconciled against the source inventory.

- See [docs/datasets.md](docs/datasets.md) and [docs/training-data.md](docs/training-data.md) for the dataset inventory, standardized Drive layout (`[private archive reference]/`, `[private archive reference]/`, `[private archive reference]/`, `[private archive reference]/`), recovery procedure, `training/prepare_replay.py` preparation contract, and 64-byte V3 format rules.
- See [AGENTS.md](AGENTS.md) for quarantine, provenance, and frozen allowlist (`[private archive reference].json`) requirements; local SHA-256 audit logs and catalogs are mirrored in `docs/[private archive reference]/`.

<!-- drive-retention-policy -->
## Drive organization and retention

- Local: source, metadata, manifests, provenance, reproducible tools, and active runtime weights/dependencies only. Historical raw datasets, inactive checkpoints and worker snapshots belong in the secondary Drive.
- Drive: `[private archive reference]/`, `[private archive reference]/`, `[private archive reference]/`, `[private archive reference]/`. Preserve source-relative paths and immutable snapshots; keep locator details private.
- Retire a local historical file only after matching its current SHA-256 to verified destination evidence and checking dependencies. Archive presence does not imply training eligibility; use the frozen allowlist and semantic audit.
- [Archive verification and migration history](docs/[private archive reference]/[private archive reference].md).
<!-- /drive-retention-policy -->
