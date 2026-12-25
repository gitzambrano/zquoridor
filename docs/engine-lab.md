# Engine lab

The engine lab is the set of local tools for self-play, training, arenas, and
external benchmarks. It must not change engine strength or promote a candidate.
The only GitHub Actions workflow on `main` is the manual build. Run every lab task on a local
machine or on Colab.

## Stable identities

The current external reference setup is intentionally pinned:

- Gen8 production checkpoint: `checkpoints/gen8/nnue_weights.bin` and
  `checkpoints/gen8/nnue_weights_int8.bin`; provenance is in
  `checkpoints/gen8/PRODUCTION_MANIFEST.txt` (source run `33973129847`).
- Titanium: `titaniummachine1/titanium-engine` v19.8.10, commit
  `1ac94755f69799f01b2e06869403e701bbf0bd51`.
- Frozen Titanium harness source: commit
  `0d28b7024ec0a7ac83a7f1a9282d09ec12e483a0`.
- Frozen historical comparison openings: `tools/external/openings_titanium_mined_40.jsonl`
  contains 40 empirical six-ply openings mined from Titanium self-play games.
- Versioned screening book (Normal): `tools/external/openings_normal_screen_100.jsonl` contains 100
  deterministic, legal six-ply openings (wall and labyrinth defense). It is the default for
  the candidate matrix and is intended for directional screening (50 pairs / 100 games).
- Versioned confirmation book (Normal): `tools/external/openings_normal_confirm_400.jsonl`
  contains 400 deterministic, legal six-ply openings disjoint from the screening
  and historical books. Use it for broad confirmation of finalists (up to 400 pairs / 800 games).
- Versioned tactical book (Center Rush): `tools/external/openings_center_rush_sound_5k.jsonl`
  contains 5,000 sound, search-evaluated central pawn sprints and tactical wall clashes (8 to 12 plies).
- Reference control: 200 ms/move, paired colors, `TITANIUM_PONDERING=0`.

Benchmark opening books under `tools/external/` must remain frozen during comparative evaluations.
Do not modify opening files during an evaluation campaign: a harness change creates a new benchmark protocol and must be identified
separately in reports.

`tools/external/build_pinned_titanium.sh` rebuilds Titanium from the exact external SHA. The Gen8
fallback is the versioned production checkpoint.

`tools/external/analyze_paired_arena.py` is deliberately separate from the frozen harness. It groups the
two color-swapped games of each opening and bootstraps those pairs as the independent units. Keep the
historical game-level interval for continuity, but prefer the pair-aware interval for promotion decisions.

## Lab modes

Each lab task maps to a local entry point.

- `smoke`: `build/build_tests.bat` or `build/build_tests.sh`, then the pytest suite.
- `selfplay`: generate self-play with `tools/selfplay/run_selfplay.py`.
- `train`: run an arbitrary Python trainer path plus arbitrary arguments. This makes the orchestration
  independent of a particular neural architecture; the trainer owns its model and output format.
- `arena`: invoke the internal arena runner with caller-supplied arguments.
- `titanium`: run a paired direct benchmark against the pinned Titanium, including a two-game smoke first,
  and save both historical game-level statistics and a paired-opening bootstrap report.
- `teacher`: collect raw, architecture-neutral Titanium best-move data and raw info lines.

A model with a new runtime format still needs a corresponding evaluator/weight loader in the C++ engine.
Pipeline agnosticism does not make the production engine understand an unsupported format automatically.

## Benchmark data is not teacher data

The frozen 40-opening Titanium comparison set (`tools/external/openings_titanium_mined_40.jsonl`) is an external benchmark. It must not become training data.
`training/teachers/titanium_collect.py` rejects both the benchmark file itself and any independently named
teacher corpus containing an exact opening from that set. Use an independent opening corpus, split by
whole openings, and keep a separate unseen external test set.

The raw teacher schema stores move history, side to move, Titanium best move, elapsed think time, and raw
`info` lines. A later converter can build one-hot, soft/ranking, value, or architecture-specific targets
without coupling collection to the current 354/256/209 NNUE layout.

## Promotion discipline

Keep `main` immutable during strength exploration. A candidate should normally pass code regressions,
fixed-200-ms internal H2H, NPS/behavior checks, Titanium smoke, then a paired external screen and a larger
confirmation before any strength promotion. Eighty external games are a directional screen, not proof of
parity or superiority.
