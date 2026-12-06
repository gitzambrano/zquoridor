# Earlier releases

## Release 4.03 — Unified search and clock correctness

**Production search:** Lazy Expansion + exact legal-action Sparse Policy at
all time controls. The UCI front end supports both `go movetime 200` and
`go wtime ... btime ... winc ... binc ...`; only the allocated time and
Adaptive Time differ. Unlike 4.02, changing the protocol does **not**
switch search algorithms or clear the existing MCGS tree.

The native clock now starts *before* preparing, compacting or rerooting the
graph, preventing reused-tree preprocessing from silently consuming time
outside the move budget. This is independent of named time controls.
`--eager-search` exists solely as a diagnostic comparison flag.

**NNUE policy/value checkpoint:** unchanged from the 4.01 858-input,
512-hidden temporal network. No Policy weights are promoted in 4.03.
Browser/WASM must ship that identical original checkpoint. Exact long-clock
performance and timing were checked locally, but **no competitive 3+2/5+3
Elo improvement is claimed**.

## Release 4.02 — Search (historical)

- In version 4.02, `go movetime` enabled **Lazy Expansion + Sparse Policy**.
- In version 4.02, native clocks used **Eager Expansion + Sparse Policy**. Both paths are superseded by unified Lazy in 4.03.
- Sparse Policy computes the same quantized logits as dense policy for the **legal actions**, using the model's existing canonical 209-action map. It is **not tied to any particular set of policy-head weights**.
- The release gate verified legal-policy logits/priors and the two time-control modes. Clock forfeits and invalid-game records were absent in the completed short external checks.
- The shipped weight file is still the **4.01 temporal, 858-input / 512-hidden NNUE** until a new policy-head checkpoint is installed and all native and web assets are synchronized. The search release did **not** replace the value network.
- Policy Policy25 is a separate **policy-only candidate**; promote it with the integrity-checked checkpoint and rebuild of the standalone bundle. The original float32 weights do **not** automatically represent its policy head.

See [NNUE release notes](../../data/nnue/README.md) for weight identity and compatibility.

## Release 4.01

The release promotes the selected epoch-97 network from a 100-epoch campaign.
Training uses 1,598,963 unique states, weighted averages for duplicate targets,
temporal search values, surprise weights, and a training-only auxiliary policy.
The architecture and search defaults remain compatible with version 4.0.

The candidate scored 60.5% against version 4.0 across 200 paired games at
200 ms per move. The estimated gain is +74 Elo, with a paired bootstrap
95% interval of +30 to +119 Elo. The complete screen contains 600 games
with no failures. External scores improved in both opening books against
Claustrophobia CPU and Titanium, but the improvement intervals include zero.
Claustrophobia used approximately 275 ms of actual search despite a 200 ms
request. These results do not certify equal elapsed time against Claustrophobia
or describe its GPU strength. See [the release evidence](../../data/nnue/release_evidence.json)
and [the project measurements](../plan.md).

## Release 3.0

- Updates production weights to the central fine-tune model (`multipath_phase_bucketed:512`), trained on 21.1M stored-search and balanced canonical positions.
- Resolves historical Center Rush and central opening weaknesses across all external benchmark suites.
- Outperforms historical baselines with +64.1 Elo against Claustrophobia (59.13% overall, including 59.00% on Center Rush) and +141.2 Elo against Titanium (69.00% overall).
- Demonstrates statistically verified superiority over the previous production baseline in head-to-head testing (55.50%, +38.4 Elo).
- Updates the WebAssembly engine and standalone browser bundle with the new quantized int8 weights.

## Release 2.10

- Promotes the `multipath_phase_bucketed:512` unified champion architecture with 6 wall-count value heads and 2-layer MLPs.
- The engine returns an immediate winning pawn move before any search work.
- The exact no-wall pawn-race solver and the MCAB equivalence checks are
  maintained.
- WebAssembly engine and standalone browser bundle updated with production weights.
