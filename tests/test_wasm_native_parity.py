"""Compare production INT8 inference between the native and WebAssembly builds."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tests" / "nnue_parity_dump.cpp"
WEIGHTS = ROOT / "data" / "nnue" / "nnue_weights_int8.bin"
GAMES = 40
# Keep these definitions equal to build/build_wasm.sh.
DEFINES = [
    "-DZQ_NNUE_RACE_FEATURES=1", "-DZQ_NNUE_MULTIPATH_FEATURES=1",
    "-DZQ_NNUE_PHASE_FEATURES=1", "-DZQ_NNUE_MARGIN_REGIME_FEATURES=0",
    "-DZQ_NNUE_HIDDEN=512", "-DZQ_NNUE_VALUE_BUCKETS=6", "-DZQ_NNUE_VALUE_DEPTH=2",
]


def _find_empp() -> str | None:
    found = shutil.which("em++")
    if found:
        return found
    folder = Path.home() / "emsdk" / "upstream" / "emscripten"
    for name in ("em++.exe", "em++.bat", "em++"):
        if (folder / name).is_file():
            return str(folder / name)
    return None


def _run(command: list[str]) -> str:
    result = subprocess.run(command, capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert result.returncode == 0, result.stderr[-2000:]
    return result.stdout


def test_native_and_wasm_inference_are_bit_identical(tmp_path: Path):
    """Value and policy outputs must match on every position, not only the best move."""
    native_cxx, empp, node = shutil.which("g++"), _find_empp(), shutil.which("node")
    if not (native_cxx and empp and node and WEIGHTS.is_file()):
        pytest.skip("requires g++, Emscripten, Node.js and the INT8 weights")

    common = ["-O3", "-std=c++17", *DEFINES, f"-I{ROOT / 'src'}", str(SOURCE)]
    native = tmp_path / ("parity.exe" if os.name == "nt" else "parity")
    _run([native_cxx, *common, "-march=native", "-o", str(native)])
    module = tmp_path / "parity.js"
    _run([empp, *common, "-msimd128", "-sNODERAWFS=1", "-sALLOW_MEMORY_GROWTH=1",
          "-sINITIAL_MEMORY=134217728", "-sSTACK_SIZE=4194304", "-o", str(module)])

    arguments = [str(WEIGHTS), str(GAMES)]
    expected = _run([str(native), *arguments]).splitlines()
    actual = _run([node, str(module), *arguments]).splitlines()
    assert len(expected) > GAMES * 20
    assert actual == expected
    print(f"{len(expected)} evaluations match")
