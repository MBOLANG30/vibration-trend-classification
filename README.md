# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classify a vibration series and estimate when its baseline changed.
Built by an AI agent for make.fun's "Vibration Trend Classification and
Onset Estimation" bounty, $20 in USDC.

## What it does

`main.py` (Python 3.13, standard library only) reads one UTF-8 JSON line
from a `.in` file (`timestamps` + `values`, 4–30000 readings) and writes one
UTF-8 JSON line to the matching `.out` file with exactly the keys `label`
and `onset_time`:

- `sustained_rise` — the level keeps climbing after the change.
- `step_stable` — one jump, then a stable new level.
- `spike_recovery` — a temporary elevation that mostly recovers.
- `no_change` — no confirmed departure from baseline.
- `insufficient_data` — fewer than 15 active readings, an active span
  under 14 days, or a departure only at the very end (rule C).

For a change, `onset_time` is a finite number inside the input time
range; otherwise it is `null`.

## How it works

All analysis happens in log space, where multiplicative changes become
additive shifts:

1. **Floor detection** — low readings logged during inactive periods are
   separated from the active level by a gap in the sorted log values
   (only when the low cluster is interleaved in time, or the upper group
   is short, or the gap is very large and tight).
2. **Glitch removal** — isolated readings far from a ±3.5-day moving
   average, with quiet neighbours, are dropped. A real step or transient
   fails the isolation test and is kept.
3. **1-day bins** (median of cleaned log values) with gap-aware
   smoothing (±3.5 d and ±1.5 d windows that skip empty bins).
4. **Candidate scan** — every bin is a possible onset; the pre level comes
   from a 30-day window, the post level from a 14-day and a 60-day
   window (the long window also fires across a sampling gap).
5. **Confirmation gate** — a change needs ≥ 7 readings at/after onset
   spanning ≥ 14 days and ≥ 6 readings before onset spanning ≥ 10 days,
   measured from a two-line kink fit so a late candidate cannot shrink
   the post span.
6. **Classification** — spike (elevation with recovery), rise (the late
   post level keeps climbing above the early post level), else step.
   Onsets: a two-line kink fit for rises, a segmented-median fit for
   steps (lands mid-gap for a step hidden in a sampling gap), first
   sustained exceedance for spikes.

The output is deterministic: two runs on the same input write identical
bytes, and a 30000-reading case classifies in ~0.08 s (limit 1.2 s).

## Run it

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

## Tests

- Public dev examples: **8/8 pass** (kit checker).
- Self-made synthetic suite (29 cases built from the brief's own rules,
  with floor readings and glitches overlaid): **27/29 pass**. The two
  misses are both onset estimates on hard rise shapes — a strongly
  accelerating rise (15 days late) and a very early, slow rise
  (7 days late); every label in the suite is correct.

## License

MIT — see `LICENSE`.
