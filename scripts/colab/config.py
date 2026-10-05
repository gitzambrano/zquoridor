"""Central configuration and worker registry for Colab automation in Zquoridor.

This module defines worker profiles, notebook URLs, CDP ports, and the resilient
bootloader template executed on Google Colab virtual machines.
"""

from typing import Dict, Any, List

# Worker configurations for distributed Google Colab self-play generation.
WORKERS: Dict[int, Dict[str, Any]] = {
    1: {
        "name": "Colab 1",
        "worker_id": 1,
        "account": "worker-1@example.invalid",
        "profile_dir": r"COLAB_PRIVATE_PROFILE_1",
        "notebook_url": "https://colab.research.google.com/drive/NOTEBOOK_ID_1",
        "cdp_port": 9001,
        "target_keywords": ["run_colab_worker.py", "baseline_selfplay", "zquoridor"],
        "target_shard_prefix": "c1_",
        "drive_dir": "/content/drive/MyDrive/zquoridor_data/baseline_selfplay",
        "total_games": 80000,
        "positions": "tools/external/openings_center_rush_sound_5k.jsonl",
        "extra_args": "--seed 1000001 --playout-cap --time-ms 400 --cheap-time-ms 50 --full-search-opening-plies 14 --full-search-prob 0.35",
    },
    2: {
        "name": "Colab 2",
        "worker_id": 2,
        "account": "worker-2@example.invalid",
        "profile_dir": r"COLAB_PRIVATE_PROFILE_2",
        "notebook_url": "https://colab.research.google.com/drive/NOTEBOOK_ID_2",
        "cdp_port": 9002,
        "target_keywords": ["run_colab_worker.py", "baseline_selfplay", "zquoridor"],
        "target_shard_prefix": "c2_",
        "drive_dir": "/content/drive/MyDrive/zquoridor_data/baseline_selfplay",
        "total_games": 80000,
        "positions": "tools/external/openings_irregular_bank.jsonl",
        "extra_args": "--seed 2000002 --playout-cap --time-ms 400 --cheap-time-ms 50 --full-search-opening-plies 14 --full-search-prob 0.35",
    },
    3: {
        "name": "Colab 3",
        "worker_id": 3,
        "account": "worker-3@example.invalid",
        "profile_dir": r"COLAB_PRIVATE_PROFILE_3",
        "notebook_url": "https://colab.research.google.com/drive/NOTEBOOK_ID_3",
        "cdp_port": 9003,
        "target_keywords": ["run_colab_worker.py", "baseline_selfplay", "zquoridor"],
        "target_shard_prefix": "c3_",
        "drive_dir": "/content/drive/MyDrive/zquoridor_data/baseline_selfplay",
        "total_games": 80000,
        "positions": "tools/external/openings_targeted_weakness_bank.jsonl",
        "extra_args": "--seed 3000003 --playout-cap --time-ms 400 --cheap-time-ms 50 --full-search-opening-plies 14 --full-search-prob 0.35",
    },
    4: {
        "name": "Colab 4",
        "worker_id": 4,
        "account": "worker-4@example.invalid",
        "profile_dir": r"COLAB_PRIVATE_PROFILE_4",
        "notebook_url": "https://colab.research.google.com/drive/NOTEBOOK_ID_4",
        "cdp_port": 9004,
        "target_keywords": ["run_colab_worker.py", "baseline_selfplay", "zquoridor"],
        "target_shard_prefix": "c4_",
        "drive_dir": "/content/drive/MyDrive/zquoridor_data/baseline_selfplay",
        "total_games": 80000,
        "positions": "tools/external/openings_targeted_weakness_bank.jsonl",
        "extra_args": "--seed 4000004 --playout-cap --time-ms 400 --cheap-time-ms 50 --full-search-opening-plies 14 --full-search-prob 0.35",
    },
    5: {
        "name": "Colab 5",
        "worker_id": 5,
        "account": "worker-5@example.invalid",
        "profile_dir": r"COLAB_PRIVATE_PROFILE_5",
        "notebook_url": "https://colab.research.google.com/drive/NOTEBOOK_ID_5",
        "cdp_port": 9005,
        "target_keywords": ["run_colab_worker.py", "baseline_selfplay", "zquoridor"],
        "target_shard_prefix": "c5_",
        "drive_dir": "/content/drive/MyDrive/zquoridor_data/baseline_selfplay",
        "total_games": 80000,
        "extra_args": "--seed 5000005 --mc-obvious-plies 10 --mc-temp-obvious 2.5 --mc-temp-opening 1.2 --mc-temp-decay-plies 30 --mc-temp-end 0.12 --playout-cap --time-ms 400 --cheap-time-ms 200 --cheap-time-end-ms 50 --cheap-time-decay-plies 30 --full-search-opening-plies 14 --full-search-prob 0.35",
    },
    6: {
        "name": "Colab 6",
        "worker_id": 6,
        "account": "worker-6@example.invalid",
        "profile_dir": r"COLAB_PRIVATE_PROFILE_6",
        "notebook_url": "https://colab.research.google.com/drive/NOTEBOOK_ID_6",
        "cdp_port": 9006,
        "target_keywords": ["run_colab_worker.py", "selfplay_targeted_weakness", "selfplay_15m", "zquoridor", "Remessa 2", "zchezz"],
        "target_shard_prefix": "c6_",
        "drive_dir": "/content/drive/MyDrive/zquoridor_data/selfplay_targeted_weakness",
        "positions": "tools/external/openings_targeted_weakness_bank.jsonl",
    },
    7: {
        "name": "Colab 7",
        "worker_id": 7,
        "account": "worker-7@example.invalid",
        "profile_dir": r"COLAB_PRIVATE_PROFILE_7",
        "notebook_url": "https://colab.research.google.com/drive/NOTEBOOK_ID_7",
        "cdp_port": 9007,
        "target_keywords": ["run_colab_worker.py", "selfplay_targeted_weakness", "selfplay_15m", "zquoridor", "Remessa 2", "zchezz"],
        "target_shard_prefix": "c7_",
        "drive_dir": "/content/drive/MyDrive/zquoridor_data/selfplay_targeted_weakness",
        "positions": "tools/external/openings_targeted_weakness_bank.jsonl",
    },
}

# Aliases mapping worker strings/names to canonical integer IDs
WORKER_ALIASES: Dict[Any, int] = {
    1: 1,
    "1": 1,
    "c1": 1,
    "colab1": 1,
    2: 2,
    "2": 2,
    "c2": 2,
    "colab2": 2,
    3: 3,
    "3": 3,
    "c3": 3,
    "colab3": 3,
    4: 4,
    "4": 4,
    "c4": 4,
    "colab4": 4,
    5: 5,
    "5": 5,
    "c5": 5,
    "colab5": 5,
    6: 6,
    "6": 6,
    "c6": 6,
    "colab6": 6,
    "zchezz": 6,
    "worker-6": 6,
    7: 7,
    "7": 7,
    "c7": 7,
    "colab7": 7,
    "zbrain": 7,
    "worker-7": 7,
}


def resolve_worker_key(key: Any) -> int:
    """Normalize input worker identifier to canonical integer worker ID."""
    if key in WORKER_ALIASES:
        return WORKER_ALIASES[key]
    key_str = str(key).strip().lower()
    if key_str in WORKER_ALIASES:
        return WORKER_ALIASES[key_str]
    try:
        val = int(key_str)
        if val in WORKERS:
            return val
    except ValueError:
        pass
    raise ValueError(f"Unknown worker identifier: {key}. Supported: {list(WORKERS.keys())}")


def get_all_worker_keys() -> List[int]:
    """Return all canonical worker IDs."""
    return list(WORKERS.keys())


# Resilient Python/bash bootloader executed inside the Colab cell.
# Automatically recovers repository state when the free VM recycles after 12 hours.
BOOTLOADER_TEMPLATE = """from google.colab import drive
import os

if not os.path.exists('/content/drive/MyDrive'):
    drive.mount('/content/drive')

if not os.path.exists('/content/zquoridor'):
    !git clone https://github.com/gitzambrano/zquoridor.git /content/zquoridor

%cd /content/zquoridor
!git pull origin main
!bash build/build_selfplay.sh
!python tools/selfplay/run_colab_worker.py --worker-id {worker_id} --drive-dir {drive_dir} {cmd_args}"""
