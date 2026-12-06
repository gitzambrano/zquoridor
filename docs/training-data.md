# Training data contract

This document defines the state format, target semantics, and validation
requirements. Supply approved inputs explicitly through the training
configuration.

## Canonical state and targets

Every prepared row uses the current mover frame. Player 1 positions mirror
rows before encoding. Actions contain 81 pawn destinations, 64 horizontal wall
slots, and 64 vertical wall slots. Values are signed targets in [-1, 1].

Required arrays are `own_pawn`, `opp_pawn`, `walls_h`, `walls_v`, `own_dist`,
`opp_dist`, `walls_left_own`, `walls_left_opp`, `policy`, `value`, `weight`,
and `is_val`. Each policy has 209 finite, nonnegative entries with unit sum.
NPZ inputs require `group_id` or `opening_index`. Directory inputs can instead
carry a verified group-separation certificate in `dataset.manifest.json`.

Optional arrays include `aux_policy_target`, `policy_sample_weight`,
`value_sample_weight`, `aux_sample_weight`, `search_depth`, `search_nodes`,
and `search_budget_ms`. A zero head weight means that the row has no target
for that head. A normalized placeholder policy then contributes zero loss.

## Provenance and input verification

Record the source, parent hashes, generator settings, transformations, and
split lineage for each dataset. Keep provenance, input lists, and inventory
reports in private storage.

Verify the selected source versions and their SHA-256 values against the
private input manifest before training. For an archive, verify the package
and its member inventory before placing approved files in a training input
directory. Keep unaudited and quarantined data outside the input paths.

A 27-byte legacy record does not preserve the original mover. A 32-byte V2
record does not contain a complete V3 policy target. Prepare raw records
and verify the canonical fields and groups before training.

## Evidence weights

The mixer preserves existing per-head multipliers. It applies the source
quality multiplier separately to policy, value, and auxiliary policy. A
recorded search effort can add a square-root multiplier limited to 0.5 to 2.
Effort references belong to a single search family. Alpha-beta depth and MCTS
simulations are not interchangeable. Missing effort metadata adds no bonus.
Head multipliers have a default cap of 12. Source sample weights have a cap
of 30 before pool normalization.

For a state, the mixer accumulates each head target with that head's evidence
mass. It divides by the head mass to obtain the target. It stores head mass
divided by base mass as the corresponding sample multiplier. Thus a dense
policy can dominate policy supervision without changing the value target.
The auxiliary policy retains its own target and mass.

The shared training recipe can add a frozen-reference surprise multiplier.
Its raw signal is KL from the current-position search policy to the frozen
production prior. The cache identity binds the dataset, reference, and code.
Separate training-only scales preserve policy and auxiliary evidence mass.
The recipe never scales value weights or the source mass array. Source
confidence and search effort remain independent of surprise. Recipe ablations
disable only this additional multiplier.

Entropy does not determine confidence. A forced tactical move can correctly
have a concentrated policy. An array of 209 entries can still contain a
truncated top-eight distribution. Policy provenance, search effort, and
temporal coverage determine quality. Gumbel policy completion includes
estimates for actions outside the searched set. Dense support does not mean
that search examined every action equally.

## Rich snapshots and temporal values

Prefer `positions.jsonl` and `targets.jsonl` over a cached `targets.npz`.
Join labels by position ID. Teacher labels store values and policies inside
the `target` object. Preserve the full current-position policy. Never build
a policy target from future moves.

Repeated IDs retain each corresponding annotation in occurrence order. The
mixer then averages their evidence by canonical state. It does not replace
all repeated searches with the final annotation. Repeated rows do not count
as distinct states in the dataset report.

Gumbel prefix chains form trajectory groups. Available values at exactly
0, 4, 8, and 16 plies use coefficients 0.5, 0.25, 0.125, and 0.0625.
Convert each value to the original mover perspective before averaging.
An isolated position has no future target. Do not invent a terminal result.
The rich preparer records actual future coverage and doubles the value
multiplier only for rows with an available future evaluation.

Complete games and aligned V3 shard metadata use the existing temporal
preparer. That preparer also permits a 10% known terminal-outcome component.
It uses the actual ply index, not the index of a stored record. Current root
policies remain at the original position. External teacher roots retain
their existing quality adjustments.

The campaign accepts frozen local manifests through `raw_sources`. The
adapter verifies accepted binary and metadata hashes and aligned record
counts. It creates the same ledger used for downloaded trajectories. It
does not treat an active campaign manifest as a frozen dataset.

## Splits, identity, and artifacts

Preserve trajectory groups within each source. Remove entire source groups
that cross existing splits. Remove canonical states that occur in both
splits across sources. This verifies recorded groups and exact states. It
does not certify unseen opening families when the original corpus lacks
that provenance.

A pooled source with no safe mass contributes zero weight. The manifest
records that exclusion. Other eligible sources absorb its budget. An empty
pool redistributes its budget among the remaining pools in each split.
An explicit source fraction still requires positive mass in both splits.

Hash source files and output arrays. The manifest binds source settings,
input identities, and preparation code. A changed snapshot or preparation
recipe requires a new output directory. A training checkpoint binds the
dataset, model code, initialization, configuration, optimizer, and random
states. Preserve those identities when resuming.

Generated fields, SQLite files, checkpoints, inventories, and download ledgers
remain in ignored artifact directories. A completed manifest is the dataset
completion marker. It is not a game-strength result.

The mixer sorts mapped state records in place and reduces split conflicts
in chunks. It does not allocate a full inverse index in RAM. The mapped
policy accumulators become the final target arrays. This avoids a second
full copy of each dense policy matrix during preparation.
