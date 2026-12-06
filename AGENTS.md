# Zquoridor agent rules

This document governs agent behavior, repository structure, and development safety.

## Repository map

- `README.md`: High-level external overview and usage.
- `docs/plan.md`: Single canonical roadmap, measurement records, experiment history, and dataset inventories.
- `docs/scripts.md`: Catalog of operational runners with input, output, and CLI contracts. Do not place roadmaps or training plans in this file.
- `docs/datasets.md`: Local ignored dataset inventory. `tools/dataset_inventory.py` generates its inventory section. Never commit this file.
- `data/dataset_index.json`: Tracked dataset index that `tools/dataset_inventory.py` generates.
- `docs/training-data.md`: Canonical fields, source names, target quality, and mixture semantics. Do not place collection status here.
- `src/`: Header-only C++ engine core.
- `build/`: Platform build entry points.
- `tools/`: Benchmarks, arena referees, external bot wrappers, and teaching stages.
- `training/`: Training pipelines, quantization, parity verification, and campaign controllers.

## Core responsibilities

- Keep `docs/plan.md` as the single source of truth for:
  - Current production state and benchmark measurements.
  - Complete history of trained networks and ablation studies.
  - Available dataset inventories and self-play configurations.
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
  Then run `python tools/dataset_inventory.py` and commit `data/dataset_index.json`.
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

- The central network archive is the designated secondary Google Drive, configured in the private ~/.config/colab-cli/[private archive reference] locator outside Git. Keep its account identity, folder IDs, and paths in private operator configuration. Preserve immutable snapshots from local storage and all configured Colab workers, with a source-to-destination inventory. Never claim complete coverage without reconciling every configured source, including checkpoints, and recording destination SHA-256 verification. Do not delete a source merely because an upload was reported complete.
- Maintain a separate archive catalog and a frozen, hash-pinned next-training input allowlist. Archive presence, a recent timestamp, or a matching filename never authorizes training. Keep historical, pending-audit, rejected/quarantined, and eligible inputs distinct. Record exact duplicates with their original lineage; never silently merge different targets or delete unique evidence.
- Every dataset requires a producer-authored or evidence-backed metadata record: source and parent datasets, generation dates, worker/run identity, engine names and versions, code commits, weight/checkpoint hashes, generator and command/configuration, random seeds, opening policy, search algorithm and budget, evaluation and target semantics (including side-to-move convention), format/schema, filters and transforms, game/position counts, file hashes, split/group lineage, quality audit results, and known limitations. Explicitly mark missing fields unknown and distinguish recorded, measured, and inferred evidence. Do not fabricate historical parameters.
- Preserve original producer metadata and correction history. Re-audit corrected data and identify derived targets/checkpoints invalidated by earlier errors. Never place known-bad or unaudited archived inputs in a training search path. A next-training recipe must specify exact dataset versions, hashes, target compatibility, inclusion/exclusion reasons, mixture weights and split rules. Verify the allowlist before each training run; fail closed if the required evidence is absent.
- Keep generated manifests, raw data and private archive inventories outside Git except repository metadata already designated as tracked. Update the canonical project documentation and catalog when training eligibility, provenance or archive coverage changes.
- Reject 27-byte legacy shards from modern training; the original mover cannot be reconstructed. A 32-byte V2 record is not a complete V3 policy target. Verify canonical mover-frame states, 209-action policies, aligned metadata, separate head evidence, temporal perspective transforms, group separation and cross-source state overlap. Do not promote raw Wall Drops, Gumbel or self-play archives to training inputs without the canonical preparation and audit required by docs/training-data.md.
- Follow the archive recovery procedure in `docs/training-data.md`. Verify the ZIP and member inventory before placing any approved file in a training input directory.

- Retain historical raw datasets and inactive checkpoints in the secondary Drive, not in the local project. Keep only code, metadata, manifests, evidence and required active runtime dependencies locally. Verify current SHA-256 against destination evidence and review dependencies before deleting any source. See the README for the archive layout.

## Local environment

Machine-specific paths, accounts and vaults live in `AGENTS.local.md`, which Git ignores. Read it when present. Never copy those details into tracked files.
