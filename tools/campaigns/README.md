# Campaign scripts

This directory holds scripts that built one specific dataset or ran one specific
campaign. Each script contains fixed input and output paths for that campaign.
The generic runners remain in `tools/`, `tools/teacher/`, and `training/`.

Run a campaign script again only to reproduce its original output. For a new
dataset, use a generic runner or copy the script and change its `CONFIG`.
The provenance record of each dataset names the script that built it.
`docs/datasets.md` shows these records.

| Script | Output |
| :--- | :--- |
| `assemble_5tier_dataset.py` | `data/teaching/tiered-teaching/` by default. With `--out`, it also built `critical-teaching/`. |
| `assemble_multipath_master_dataset.py` | `data/teaching/combined-teaching/` |
| `calibrate_claustrophobia_weakness_weights.py` | `data/teaching/weighted-teaching/` |
| `assemble_unified_clean_dataset.py` | `data/teaching/prepared_training/` |
| `assemble_weakness_dataset.py` | `data/teaching/weakness-teaching/` |
| `assemble_200k_dataset.py` | `data/teaching/sharpened-teaching/` |
| `build_center_rush_priority_dataset.py` | `data/teaching/center-rush-teaching/` |

Other campaign scripts remain at their original paths because GitHub workflows
call them by path. These scripts are `tools/release_410.py`,
`tools/run_v3_search_screening.py`, and `tools/run_v3_search_confirmation.py`.
Each of those workflows starts when its own file changes on `main`.
