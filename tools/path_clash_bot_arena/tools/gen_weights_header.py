#!/usr/bin/env python3
"""Convert data/nnue/nnue_weights_int8.bin into a static C++ array (nnue_weights_data.h).

The arena's Class A requires a single JavaScript source file that runs in a
read-only container without network access, so the engine cannot open the
weights file at runtime. Compiling the bytes into the WASM binary lets
loadNnueFromMemory() in engine_bridge.cpp read them directly from memory.

Usage:
    python3 gen_weights_header.py <input.bin> <output.h>
"""
import sys


def main():
    if len(sys.argv) != 3:
        print(f"uso: {sys.argv[0]} <entrada.bin> <saida.h>", file=sys.stderr)
        sys.exit(1)
    in_path, out_path = sys.argv[1], sys.argv[2]

    with open(in_path, "rb") as f:
        data = f.read()

    with open(out_path, "w") as f:
        f.write("// The weight header generator writes this file.\n")
        f.write(f"// Embedded NNUE checkpoint size: {len(data)} bytes.\n")
        f.write("#pragma once\n")
        f.write("#include <cstddef>\n\n")
        f.write("static const unsigned char kNnueWeightsData[] = {\n")
        line = []
        for i, b in enumerate(data):
            line.append(f"0x{b:02x}")
            if len(line) == 20:
                f.write(",".join(line) + ",\n")
                line = []
        if line:
            f.write(",".join(line) + "\n")
        f.write("};\n")
        f.write(f"static const size_t kNnueWeightsLen = {len(data)};\n")

    print(f"OK: {out_path} ({len(data)} bytes embutidos)")


if __name__ == "__main__":
    main()
