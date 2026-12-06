# Zquoridor agent rules

This document governs agent behavior, repository structure, and development safety.

## Repository map

- `README.md`: High-level external overview and usage.
- `docs/plan.md`: Public roadmap, benchmark results, and release status.
- `docs/scripts.md`: Catalog of operational runners with input, output, and CLI contracts. Do not place roadmaps or training plans in this file.
- `artifacts/private/`: Ignored operator records, inventories, and audit evidence.
- `docs/training-data.md`: Canonical fields, target quality, and mixture semantics. Do not place collection status here.
- `src/`: Header-only C++ engine core.
- `build/`: Platform build entry points.
- `tools/`: Benchmarks, arena referees, external bot wrappers, and teaching stages.
- `training/`: Training pipelines, quantization, parity verification, and campaign controllers.

## Core responsibilities

- Keep `docs/plan.md` as the single source of truth for:
  - Current production state and benchmark measurements.
  - Future improvement roadmap and promotion gates.
- Keep `docs/scripts.md` strictly as a reference catalog:
  - Document what each script does.
  - Document input files, output artifacts, default `CONFIG`, and CLI overrides.
  - Never place future plans, experiment logs, or roadmap text in `docs/scripts.md`.

## Change rules

- Write all comments, documentation, CLI text, and commit messages in formal technical English.
- Follow the rules in `skills/writing-rules/SKILL.md` for project prose.
- Keep operational Python runners generic:
  - Place default parameters in the top-level `CONFIG` dictionary.
  - Run scripts without arguments to execute default workflows.
  - Use CLI flags strictly as single-invocation overrides.
- Use `training/train_nnue.py` as the public training entry point. Keep model,
  mixture, and campaign implementations in internal modules. Keep experiment
  recipes under `experimental/experiments/`. Do not add one public trainer per model.
- Preserve policy, value, and auxiliary evidence separately when mixing data.
  Require all configured recent worker snapshots before a full architecture campaign.
- Keep datasets, checkpoints, binaries, external bots, logs, and raw benchmark outputs outside Git.
- Give every new dataset a provenance record. Use `training/dataset_provenance.py` in the generator.
  Then run `python tools/dataset_inventory.py` to update the private inventory.
- Put a script for one specific dataset or campaign in `tools/campaigns/`. Keep generic runners in `tools/` and `training/`.
- Do not import a campaign script from a generic runner. Move the shared logic into a generic module.
- Before you run a campaign script, read it. A dataset script can write to `data/` when it starts.
- Give every new script a module docstring. Then run `python tools/script_catalog.py`.
- Create a new experiment with `python training/new_experiment.py --name <name>`.
- Update `docs/plan.md` whenever you measure results, observe regressions, or make architectural decisions.

## Build and verification

- Use `build/build_tests.bat` (Windows) or `build/build_tests.sh` (Linux) for correctness tests.
- Use `build/build_all.bat` or `build/build_all.sh` for complete native builds.
- Keep export lists in `build_wasm.bat` and `build_wasm.sh` synchronized.
- Run Python import, syntax, and focused test checks after script modifications.
- Preserve NNUE Python and C++ parity and deterministic engine tests.
- Require paired game evidence before promoting search or network changes.
- Strict promotion requirement: A new candidate network must strictly outperform the previous production network across every dimension: head-to-head vs Main, vs Claustrophobia, vs Titanium, and across all opening books (Normal and Center Rush). Underperformance in any single category disqualifies promotion.

## Engine safety

- Preserve legal move and path guarantees when modifying `src/rules.hpp` or `src/dsu.hpp`.
- Keep search heuristics behind runtime configuration toggles until they pass correctness and strength checks.
- Keep long browser searches in the Web Worker and bounded by time budgets.

## Cloud operations and repository organization

- Keep current Colab implementations under `colab/` according to `colab/layout.json`.
- Read `colab/AGENTS.md` and `colab/README.md` before cloud operations.
- Use `docs/repository-layout.md` for source roles and compatibility rules.
- Keep generated reports and environments under ignored `artifacts/` directories.
- Preserve frozen snapshots and active experiments during source cleanup.

## Network archive and training input control

- Keep archive account identities, folder IDs, paths, dataset names, manifests and training input mappings out of Git, in private operator configuration and `artifacts/private/`.
- Give every dataset a provenance record: sources and parents, dates, worker and run, engine version and commit, weight hashes, generator command, seeds, opening policy, search budget, target semantics and perspective, schema, filters, counts, file hashes, split lineage, audit results and known limits. Mark a missing field `unknown`; label each value recorded, measured or inferred. Never invent historical parameters.
- Train only from a frozen, hash-pinned allowlist. Archive presence, a recent timestamp or a matching file name never authorizes training. Fail closed when evidence is missing.
- Keep historical, pending-audit, quarantined and eligible inputs apart. Never put known-bad or unaudited data in a training path.
- Write each training recipe with exact dataset versions, hashes, target compatibility, inclusion reasons, mixture weights and split rules.
- Preserve original producer metadata and correction history. After a correction, re-audit the data and list the derived targets and checkpoints it invalidates.
- Reject 27-byte legacy shards. A 32-byte V2 record is not a V3 policy target. Prepare and audit raw Wall Drops, Gumbel and self-play archives as `docs/training-data.md` requires before training on them.
- Restore archives with the procedure in `docs/training-data.md`: verify the ZIP and its member inventory first.
- Back up every source and verify destination SHA-256 before deleting it. Never delete a source because an upload reported success.
- Keep historical raw datasets and inactive checkpoints in the private archive; keep only code, metadata and active runtime files locally.

## Local environment

Machine-specific paths, accounts and vaults live in `AGENTS.local.md`, which Git ignores. Read it when present. Never copy those details into tracked files.
