// Print the exact production INT8 inference results for a fixed set of
// positions. tests/test_wasm_native_parity.py builds this file natively and
// as WebAssembly SIMD, then compares both outputs bit by bit.
//
// Usage: nnue_parity_dump <nnue_weights_int8.bin> <games>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "rules.hpp"
#include "nnue.hpp"
using namespace qr;

static uint32_t bits(float value) {
    uint32_t out;
    std::memcpy(&out, &value, sizeof(out));
    return out;
}

int main(int argc, char** argv) {
    if (argc != 3 || !loadWeightsQuant(argv[1])) {
        std::fprintf(stderr, "cannot load the INT8 weights\n");
        return 1;
    }
    const int games = std::atoi(argv[2]);
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    for (int game = 0; game < games; game++) {
        State state = initialState();
        for (int ply = 0; ply < 60 && winner(state) == -1; ply++) {
            for (int perspective = 0; perspective < 2; perspective++) {
                AccumulatorQuant acc = buildAccumulatorQuant(state, perspective);
                std::array<float, POLICY_OUT> policy;
                forwardPolicyQuant(acc, policy);
                uint64_t hash = 1469598103934665603ull;
                int best = 0;
                for (int i = 0; i < POLICY_OUT; i++) {
                    hash = (hash ^ bits(policy[i])) * 1099511628211ull;
                    if (policy[i] > policy[best]) best = i;
                }
                std::printf("%d %d %d %08x %d %016llx\n", game, ply, perspective,
                            bits(forwardValueWLQuant(acc)), best, (unsigned long long)hash);
            }
            auto moves = legalMoves(state).toVector();
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            state = applyMove(state, moves[rng % moves.size()]);
        }
    }
    return 0;
}
