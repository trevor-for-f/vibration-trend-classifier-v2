# Vibration Trend Classifier

An entry for make.fun's
[Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
bounty. Given a vibration amplitude time series, it decides what kind of
trend the baseline follows and, for a genuine change, estimates the day
the change began.

## Labels

- `sustained_rise` — the baseline keeps rising through the end of the
  series (linearly, accelerating, in two stages, or slowing but still
  rising).
- `step_stable` — the baseline moves to a persistent higher plateau,
  abruptly, across an inactive period, or along a finite ramp. The
  onset is when the transition begins.
- `spike_recovery` — a genuine multi-reading, multi-day elevation
  peaks and then recovers fully or mostly toward the earlier baseline.
- `no_change` — the baseline stays essentially unchanged, including
  negligible drift; temporary effects alone do not count.
- `insufficient_data` — fewer than 15 active readings, an active span
  under 14 days, or a clear upward departure only at the very end that
  cannot yet be confirmed.

For change labels, `onset_time` is the estimated onset in days; for
`no_change` and `insufficient_data` it is `null`.

## How to run

Python 3.13, standard library only:

```
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Each `*.in` file in the input directory holds one JSON object
`{"timestamps": [...], "values": [...]}` (elapsed days and positive
amplitudes). The program writes a matching `<stem>.out` file holding
`{"label": ..., "onset_time": ...}`. Runs are deterministic, and a
30000-point case finishes well inside the 1.2 s per-case cap.

## How it works

All level work happens in log10 space, with robust statistics
(medians and 75th percentiles) throughout:

1. **Floor split.** Low inactive readings are separated from active
   ones when a large gap in the sorted log values really looks like
   a floor — the high side spread through time — rather than a step
   or a spike block.
2. **Glitch removal.** Isolated readings far from both neighbour
   medians and from the local smoothed level are dropped from the
   shape analysis (they still count toward the 15-active-reading
   rule).
3. **Insufficient-data rules.** Fewer than 15 active readings, or an
   active span under 14 days, is `insufficient_data` regardless of
   shape.
4. **Spike check.** A rolling high-level series (75th percentile of
   daily bin levels) tracks the operating level through daily and
   weekly cycles. A sustained run around its peak that does not
   recur, does not look like a restart transient after a gap, and
   recovers toward the earlier baseline is a `spike_recovery`.
5. **Change search.** On a 7-day smoothed series, anchored models
   compete: a step (two constants) against rises that start exactly
   at the pre-change level — a line in log space, a line in value
   space, and a quadratic for accelerating rises. A change must be
   material, statistically significant, backed by enough readings
   before and after the onset, and still elevated (or still rising)
   at the end; negligible drift is rejected.
6. **Onset refinement.** Steps and spikes are located by scanning
   the raw readings for the first sustained departure; rises use the
   anchored split on a finer 3-day series, corrected by a
   two-segment fit for staged rises, a rolling-median departure
   scan with slope extrapolation, and a convex-quadratic override
   for accelerating rises. The reported onset is the midpoint
   between the readings bracketing the departure.
7. **Tail rule.** A clear departure only at the very end, too recent
   to confirm, is `insufficient_data` — unless it decays like a
   restart transient or returns to an earlier high regime.

Sliding sorted windows and prefix sums keep every stage O(n log n)
or better, so dense 30000-point series stay fast.
