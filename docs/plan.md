# Project state and roadmap

## Production

Zquoridor 4.10 uses the 4.03 search implementation and updates the INT8
policy head. The production model has 858 inputs, 512 hidden units, six
value heads, and 209 policy outputs. See the [release notes](releases/4.10.md)
for model identity, verification, and paired benchmark results.

The fixed-time policy comparison on the earlier search measured 54.13%
head-to-head against the previous policy. Against Claustrophobia CPU, the
new policy scored 65.38%. The previous policy scored 61.13%. The confidence
intervals for improvements include zero.

## Outstanding measurements

- Establish the strength of 4.10 against 4.03 at native 3+2 and 5+3 clocks.
- Measure search and network changes independently against the production
  baseline. Use paired games and report the result for each opening book.

## Inference parity

The native and WebAssembly SIMD builds of the 4.10 INT8 network return
bit-identical value and policy outputs on 4,800 evaluations. Run
`python -m pytest tests/test_wasm_native_parity.py` again before each
candidate release. This test covers network inference, not search.

## Promotion gate

A candidate network must outperform production against Main, Claustrophobia,
and Titanium under both the Normal and Center Rush opening books. Report
each comparison separately. See the [engine lab](engine-lab.md) for the
benchmark procedures and [release history](releases/history.md) for prior baselines.
