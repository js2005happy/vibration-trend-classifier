# Vibration Trend Classification

`main.py` (Python 3.13 standard library only) classifies a vibration time
series and estimates the onset of any change. It reads one JSON line
`{"timestamps": [...], "values": [...]}` from a `.in` file in
`MAKEFUN_INPUT_DIR` and writes `{"label": ..., "onset_time": ...}` to the
matching `.out` file in `MAKEFUN_OUTPUT_DIR`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data` (rules A/B/C from the brief).

Method, all in log space: inactive floor readings are removed (largest
multiplicative gap, Otsu fallback, validated as floor vs step by level
ratio and time interleaving); isolated glitches are removed with a
local-median filter; rules A/B/C decide `insufficient_data`; a one-sided
step-change scan finds the change; the onset is located by walking back
from the split against a trailing baseline; the post-onset shape decides
the label. Deterministic, no network, no model calls.

Local test: 8/8 public examples pass the kit's checker; 48/48 synthetic
cases (12 per change label, with gaps, floor blocks, cycles, glitches and
restart transients) and the rule-C edge cases pass. A 30,000-point input
runs in ~0.2 s (cap 1.2 s).

Entry for the make.fun bounty
[Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).
