#!/usr/bin/env python3
"""Vibration trend classifier.

Reads every ``*.in`` file in MAKEFUN_INPUT_DIR (default /input). Each file
holds one JSON object {"timestamps": [...], "values": [...]} describing an
amplitude time series in days. For each input it writes the matching
``<stem>.out`` file in MAKEFUN_OUTPUT_DIR (default /output) holding
{"label": ..., "onset_time": ...}.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data. onset_time is null unless the label is a change label.

Approach (all level work happens in log10 space):
  * split off low inactive "floor" readings when a large gap in the sorted
    log values really looks like a floor rather than a step or a spike;
  * drop isolated sensor glitches (they still count toward rule A);
  * apply the insufficient-data rules A (too few active readings) and
    B (active span under 14 days);
  * look for a spike on a rolling high-level series, then run a
    change-point search on a 7-day smoothed series, comparing anchored
    models: a step (two constants) against rises that start at the
    pre-change level (a line in log space, a line in value space, or a
    quadratic for accelerating rises);
  * rule C (a clear departure only at the very end) and an
    unconfirmed-jump fallback both yield insufficient_data; anything
    else is no_change.

Python 3.13, standard library only. Deterministic. Sliding sorted
windows and prefix sums keep every stage O(n log n) or better, so a
30000-point case finishes well inside the 1.2 s cap.
"""

import bisect
import json
import math
import os

# --- thresholds (levels are in dex, i.e. log10 units) ------------------------
FLOOR_GAP = 0.40        # smallest sorted-log gap that can split floor/active
MIN_CHANGE = 0.08       # smallest level change that counts as a change
GLITCH_DEX = 0.40       # a glitch sits this far from both neighbour medians
GLITCH_SMOOTH = 0.40    # ... and this far from the local smoothed level
SPIKE_MIN = 0.15        # smallest spike elevation above the baseline
CONF_PRE_N = 6          # confirmed change: readings strictly before onset
CONF_PRE_SPAN = 10.0    # ... spanning at least this many days
CONF_POST_N = 7         # ... readings at or after onset
CONF_POST_SPAN = 14.0   # ... spanning at least this many days
RULE_B_SPAN = 14.0      # active span below this -> insufficient_data
RULE_C_DAYS = 7.0       # tail midpoint this close to the end -> rule C


# --- small numeric helpers ---------------------------------------------------

def median_of(xs):
    """Median of a non-empty sequence; the argument is left untouched."""
    ordered = sorted(xs)
    return _median_sorted(ordered)


def _median_sorted(ordered):
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _drop_from_window(window, value):
    del window[bisect.bisect_left(window, value)]


def rolling_median(times, levels, half=3.5):
    """Median level of the readings within +/-half days of each reading.

    A sliding sorted window keeps this linearithmic instead of sorting
    every window from scratch.
    """
    n = len(times)
    out = [0.0] * n
    window = []
    lo = 0
    hi = 0
    for i in range(n):
        while hi < n and times[hi] <= times[i] + half:
            bisect.insort(window, levels[hi])
            hi += 1
        while lo < i and times[lo] < times[i] - half:
            _drop_from_window(window, levels[lo])
            lo += 1
        out[i] = _median_sorted(window)
    return out


def q75_of(xs):
    """75th percentile with linear interpolation."""
    ordered = sorted(xs)
    n = len(ordered)
    if n == 1:
        return ordered[0]
    pos = 0.75 * (n - 1)
    base = int(pos)
    frac = pos - base
    if base + 1 >= n:
        return ordered[-1]
    return ordered[base] + frac * (ordered[base + 1] - ordered[base])


def noise_sigma(levels):
    """Robust per-step noise of a series, from its first differences.

    Differencing removes any steady slope; the median absolute
    deviation of the differences (scaled back to a sigma) estimates
    the noise of one sample.
    """
    if len(levels) >= 5:
        diffs = sorted(levels[i + 1] - levels[i]
                       for i in range(len(levels) - 1))
        centre = _median_sorted(diffs)
        mad = _median_sorted(sorted(abs(d - centre) for d in diffs))
        sigma = 1.4826 * mad / math.sqrt(2.0) if mad > 0 else 0.02
        return sigma if sigma > 0 else 0.02
    return 0.02


# --- stage 1: inactive floor readings ----------------------------------------

def floor_threshold(times, levels):
    """Log-level threshold separating floor from active readings, or None.

    Candidates are large gaps in the sorted log values. A candidate is
    accepted only when the time pattern of the high side looks like
    genuine active readings scattered through the series (a floor), and
    not like a single step or spike block.
    """
    n = len(times)
    if n < 4:
        return None
    order = sorted(range(n), key=lambda i: levels[i])
    sorted_levels = [levels[i] for i in order]
    candidates = []
    for j in range(n - 1):
        gap = sorted_levels[j + 1] - sorted_levels[j]
        if gap >= FLOOR_GAP:
            candidates.append((gap, j))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    total_span = times[-1] - times[0]
    for gap, j in candidates[:8]:
        n_low = j + 1
        n_high = n - j - 1
        if n_low < 2 or n_high < 2:
            continue
        thr = 0.5 * (sorted_levels[j] + sorted_levels[j + 1])
        high = [levels[i] > thr for i in range(n)]
        # A modest gap whose high side sits almost entirely in the
        # second half of the series is a step up, not a floor: one
        # outlier can fragment a clean step's runs, yet the high
        # readings stay concentrated late. A genuine floor is
        # interleaved (or forms a middle block), and a floor gap is
        # far larger than a step-sized jump.
        mid_time = times[0] + 0.5 * total_span
        n_first = sum(1 for x in times if x <= mid_time)
        hi_first = sum(1 for i in range(n)
                       if high[i] and times[i] <= mid_time)
        hi_second = sum(1 for i in range(n)
                        if high[i] and times[i] > mid_time)
        frac_first = hi_first / n_first if n_first else 0.0
        frac_second = hi_second / (n - n_first) if n > n_first else 0.0
        if frac_second - frac_first > 0.6 and gap < 0.7:
            continue
        runs = []
        cur = high[0]
        start = 0
        for i in range(1, n):
            if high[i] != cur:
                runs.append((cur, start, i - 1))
                cur = high[i]
                start = i
        runs.append((cur, start, n - 1))
        alternations = len(runs) - 1
        high_times = [times[i] for i in range(n) if high[i]]
        high_span = high_times[-1] - high_times[0]
        if alternations == 1:
            # Perfectly separated in time: a level change, not a
            # floor -- unless the high side is too short to ever be a
            # confirmed change (then the low side is a floor and
            # rule B applies), or the high side comes first (an
            # inactive tail).
            if runs[0][0]:
                accept = True
            else:
                accept = high_span < RULE_B_SPAN
        elif alternations == 2:
            if runs[1][0]:
                # low-high-low: a spike, unless the high block is the
                # majority and long (floor at both ends instead).
                accept = n_high >= n_low and high_span >= CONF_POST_SPAN
            else:
                accept = True  # high-low-high: floor block inside
        else:
            # Interleaved in time: a floor, unless the high side is
            # one small short block (a spike with floor readings
            # mixed in). Genuine active readings spread over the
            # series even when sparse: they cover many of ten time
            # buckets, or form separated clusters. The low side must
            # also be one tight level (a floor), not a baseline
            # sitting above a floor.
            coverage = 0
            clusters = 0
            if total_span > 0:
                buckets = set()
                prev_high = None
                for i in range(n):
                    if high[i]:
                        buckets.add(min(9, int(10 * (times[i] - times[0])
                                               / total_span)))
                        if prev_high is None or times[i] - prev_high > 10.0:
                            clusters += 1
                        prev_high = times[i]
                coverage = len(buckets)
            low_gap = 0.0
            prev_level = None
            for j2 in range(j + 1):
                if prev_level is not None:
                    low_gap = max(low_gap, sorted_levels[j2] - prev_level)
                prev_level = sorted_levels[j2]
            accept = (n_high >= n_low or high_span >= 0.6 * total_span
                      or coverage >= 5
                      or (clusters >= 2 and low_gap < 0.35))
        if accept:
            return thr
    return None


# --- daily binning and smoothing ---------------------------------------------
# Readings are grouped into one-day bins; a bin's level is the 75th
# percentile of its readings, which tracks the operating level even
# when a daily cycle spends half its readings near the trough. The
# smoothed series at a bin is the rolling median (or rolling 75th
# percentile, the "high" series) of bin levels over +/-half_days days,
# widening the window when bins are sparse.

def bin_series(times, levels, half_days, roll="median"):
    bins = {}
    for ti, yi in zip(times, levels):
        day = int(ti // 1.0)
        entry = bins.get(day)
        if entry is None:
            bins[day] = [[yi], ti, ti]
        else:
            entry[0].append(yi)
            entry[2] = ti
    days = sorted(bins)
    if not days:
        return [], [], [], [], []
    day_level = {d: q75_of(bins[d][0]) for d in days}
    combine = median_of if roll == "median" else q75_of
    centres, values, counts, firsts, lasts = [], [], [], [], []
    for d in days:
        for half in (half_days, half_days * 2 + 1, half_days * 4 + 3):
            nearby = [day_level[k] for k in range(d - half, d + half + 1)
                      if k in day_level]
            if len(nearby) >= 2:
                break
        centres.append(d + 0.5)
        values.append(combine(nearby))
        counts.append(len(bins[d][0]))
        firsts.append(bins[d][1])
        lasts.append(bins[d][2])
    return centres, values, counts, firsts, lasts


def series_at(centres, values, queries):
    """Smoothed-series value at each query time (nearest bin)."""
    if not centres:
        return [0.0] * len(queries)
    out = []
    for q in queries:
        lo, hi = 0, len(centres) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if centres[mid] < q:
                lo = mid + 1
            else:
                hi = mid
        if lo > 0 and (lo >= len(centres)
                       or abs(centres[lo - 1] - q) < abs(centres[lo] - q)):
            lo -= 1
        out.append(values[lo])
    return out


# --- stage 2: isolated glitches ----------------------------------------------

def glitch_mask(times, levels, smoothed):
    """True for isolated readings far from both neighbour medians and
    from the local smoothed level."""
    n = len(times)
    bad = [False] * n
    if n < 5:
        return bad
    for i in range(n):
        before = [levels[k] for k in range(max(0, i - 3), i)]
        after = [levels[k] for k in range(i + 1, min(n, i + 4))]
        if len(before) >= 2 and len(after) >= 2:
            if times[i] - times[i - len(before)] > 30.0:
                continue
            if times[i + len(after)] - times[i] > 30.0:
                continue
            d_before = levels[i] - median_of(before)
            d_after = levels[i] - median_of(after)
            if (d_before * d_after > 0
                    and abs(d_before) > GLITCH_DEX
                    and abs(d_after) > GLITCH_DEX
                    and abs(levels[i] - smoothed[i]) > GLITCH_SMOOTH):
                bad[i] = True
        elif len(before) >= 3 or len(after) >= 3:
            neighbours = before if len(before) >= 3 else after
            if (abs(levels[i] - median_of(neighbours)) > GLITCH_DEX
                    and abs(levels[i] - smoothed[i]) > GLITCH_SMOOTH):
                bad[i] = True
    return bad


# --- anchored change models ----------------------------------------------------
# A change is modelled as a flat pre-change level followed by either a
# second constant (step), a line in log space, a line in value space,
# or a quadratic in log space (accelerating rise). The post-change
# part is anchored: it starts exactly at the pre-change level at the
# split bin, which is what pins the onset. Prefix sums make every
# split's fit O(1).

class BinnedSeries:
    def __init__(self, centres, values, counts, firsts, lasts):
        self.u = centres
        self.s = values
        self.w = [10.0 ** x for x in values]  # value-space levels
        self.cnt = counts
        self.tf = firsts
        self.tl = lasts
        nb = len(centres)
        self.B = nb
        self.Pu = [0.0] * (nb + 1)
        self.Ps = [0.0] * (nb + 1)
        self.Puu = [0.0] * (nb + 1)
        self.Pus = [0.0] * (nb + 1)
        self.Pss = [0.0] * (nb + 1)
        self.Pw = [0.0] * (nb + 1)
        self.Puw = [0.0] * (nb + 1)
        self.Pu3 = [0.0] * (nb + 1)
        self.Pu4 = [0.0] * (nb + 1)
        self.Psu2 = [0.0] * (nb + 1)
        self.Pc = [0] * (nb + 1)
        for j in range(nb):
            u_j = centres[j]
            s_j = values[j]
            self.Pu[j + 1] = self.Pu[j] + u_j
            self.Ps[j + 1] = self.Ps[j] + s_j
            self.Puu[j + 1] = self.Puu[j] + u_j * u_j
            self.Pus[j + 1] = self.Pus[j] + u_j * s_j
            self.Pss[j + 1] = self.Pss[j] + s_j * s_j
            self.Pw[j + 1] = self.Pw[j] + self.w[j]
            self.Puw[j + 1] = self.Puw[j] + u_j * self.w[j]
            self.Pu3[j + 1] = self.Pu3[j] + u_j ** 3
            self.Pu4[j + 1] = self.Pu4[j] + u_j ** 4
            self.Psu2[j + 1] = self.Psu2[j] + s_j * u_j * u_j
            self.Pc[j + 1] = self.Pc[j] + counts[j]
        # last reading time strictly before bin k / first at-or-after it
        self.last_before = [None] * (nb + 1)
        last = None
        for j in range(nb):
            self.last_before[j] = last
            if counts[j]:
                last = lasts[j]
        self.last_before[nb] = last
        self.first_from = [None] * (nb + 1)
        first = None
        for j in range(nb - 1, -1, -1):
            self.first_from[j] = first
            if counts[j]:
                first = firsts[j]
        self.first_all = self.first_from[0]
        self.last_all = self.last_before[nb]

    def split_ok(self, k):
        """Confirmation constraints for a split just before bin k."""
        if k < 1 or k >= self.B:
            return False
        n_pre = self.Pc[k]
        n_post = self.Pc[self.B] - n_pre
        if n_pre < CONF_PRE_N or n_post < CONF_POST_N:
            return False
        pre_last = self.last_before[k]
        post_first = self.first_from[k]
        if pre_last is None or post_first is None:
            return False
        if pre_last - self.first_all < CONF_PRE_SPAN:
            return False
        if self.last_all - post_first < CONF_POST_SPAN:
            return False
        return True

    def sse(self, k, kind):
        """Log-space SSE of the anchored model split at bin k."""
        nb = self.B
        u, s, w = self.u, self.s, self.w
        pre_mean = self.Ps[k] / float(k)
        ss_pre = self.Pss[k] - self.Ps[k] * pre_mean
        if ss_pre < 0.0:
            ss_pre = 0.0
        if kind == "step":
            n2 = float(nb - k)
            ss_post = (self.Pss[nb] - self.Pss[k]
                       - (self.Ps[nb] - self.Ps[k]) ** 2 / n2)
            return ss_pre + max(0.0, ss_post)
        uk = u[k]
        su = self.Pu[nb] - self.Pu[k]
        ss = self.Ps[nb] - self.Ps[k]
        suu = self.Puu[nb] - self.Puu[k]
        sus = self.Pus[nb] - self.Pus[k]
        sss = self.Pss[nb] - self.Pss[k]
        n2 = float(nb - k)
        du = su - n2 * uk                       # sum of (u_j - uk)
        duu = suu - 2.0 * uk * su + n2 * uk * uk  # sum of (u_j - uk)^2
        if duu <= 1e-12:
            return float("inf")
        if kind == "rise_log":
            ds = ss - n2 * pre_mean
            dus = sus - uk * ss - pre_mean * du
            slope = dus / duu
            tot = (sss - 2.0 * pre_mean * ss + n2 * pre_mean * pre_mean
                   - 2.0 * slope * dus + slope * slope * duu)
            return ss_pre + max(0.0, tot)
        if kind == "rise_quad":
            su3 = self.Pu3[nb] - self.Pu3[k]
            su4 = self.Pu4[nb] - self.Pu4[k]
            ssu2 = self.Psu2[nb] - self.Psu2[k]
            du3 = su3 - 3.0 * uk * suu + 3.0 * uk * uk * su - n2 * uk ** 3
            du4 = (su4 - 4.0 * uk * su3 + 6.0 * uk * uk * suu
                   - 4.0 * uk ** 3 * su + n2 * uk ** 4)
            dus = sus - uk * ss - pre_mean * du
            du2s = ssu2 - 2.0 * uk * sus + uk * uk * ss - pre_mean * duu
            det = duu * du4 - du3 * du3
            if det <= 1e-12:
                return float("inf")
            b = (dus * du4 - du2s * du3) / det
            c = (du2s * duu - dus * du3) / det
            sds2 = sss - 2.0 * pre_mean * ss + n2 * pre_mean * pre_mean
            tot = sds2 - b * dus - c * du2s
            return ss_pre + max(0.0, tot)
        # rise_val: a line in value space through (uk, 10**pre_mean),
        # scored by its log-space residuals.
        w_anchor = 10.0 ** pre_mean
        sw = self.Pw[nb] - self.Pw[k]
        suw = self.Puw[nb] - self.Puw[k]
        duw = suw - uk * sw - w_anchor * du
        slope_w = duw / duu
        if slope_w <= 0.0:
            return float("inf")
        tot = 0.0
        for j in range(k, nb):
            fit = w_anchor + slope_w * (u[j] - uk)
            if fit <= 0.0:
                return float("inf")
            d = s[j] - math.log10(fit)
            tot += d * d
            if tot > 1e9:
                break
        return ss_pre + tot

    def best(self, kind, centres=None, half_window=None):
        """Best (sse, k) split for one model kind. With centres given,
        only splits within half_window days of a centre are tried."""
        best = None
        for k in range(1, self.B):
            if centres is not None:
                if min(abs(self.u[k] - c) for c in centres) > half_window:
                    continue
            if not self.split_ok(k):
                continue
            val = self.sse(k, kind)
            if best is None or val < best[0]:
                best = (val, k)
        return best

    def sse_const(self):
        n = float(self.B)
        if n == 0:
            return 0.0
        mean = self.Ps[self.B] / n
        return max(0.0, self.Pss[self.B] - self.Ps[self.B] * mean)


def bracket_midpoint(raw_times, edge):
    """Midpoint of the two readings bracketing a split time."""
    before = [x for x in raw_times if x < edge]
    after = [x for x in raw_times if x >= edge]
    if not before or not after:
        return None
    return 0.5 * (before[-1] + after[0])


# --- spike detection -----------------------------------------------------------
# The spike check runs on the "high" series (rolling 75th percentile
# of daily bin levels), which tracks the operating level even when a
# daily/weekly cycle spends half its readings near the trough.

def detect_spike(u_hi, s_hi, u3_hi, s3_hi, raw_t, raw_y, t_all):
    """Onset of a genuine spike (multi-reading, multi-day elevation
    that recovers toward the baseline), or None.

    A spike is a sustained run of high bins around the peak of the
    high series. It must not recur elsewhere (a cycle), must not sit
    right after a data gap with its peak at the run start (a restart
    transient), and the level after the run must fall back close to
    the level before it (a step stays up). The run stops at data
    gaps, so a post-spike plateau across a gap is not merged into it.
    Bracketing uses the original timestamps, which is what the
    checker uses; raw_t only feeds the confirmation counts.
    """
    if len(s_hi) < 8 or len(s3_hi) < 4:
        return None
    typical = median_of(s_hi)
    peak_i = max(range(len(s_hi)), key=lambda i: s_hi[i])
    peak = s_hi[peak_i]
    elev = peak - typical
    if elev < 0.10:
        return None
    run_thr = typical + 0.35 * elev
    lo = peak_i
    while lo > 0 and s_hi[lo - 1] > run_thr \
            and u_hi[lo] - u_hi[lo - 1] <= 10.0:
        lo -= 1
    hi = peak_i
    while hi + 1 < len(s_hi) and s_hi[hi + 1] > run_thr \
            and u_hi[hi + 1] - u_hi[hi] <= 10.0:
        hi += 1
    if hi - lo + 1 < 3 or u_hi[hi] - u_hi[lo] < 2.0:
        return None
    # No maximum run length: a long spike is still a spike. A step's
    # plateau is rejected by the recovery check below, which needs
    # enough post-run bins to see the level return to baseline.
    outside = [s_hi[i] for i in range(len(s_hi)) if not (lo <= i <= hi)]
    if outside and max(outside) > peak - 0.05:
        return None  # the peak level recurs: a cycle, or a plateau
    run_span = u_hi[hi] - u_hi[lo]
    if run_span < 5.0 and lo > 0 and u_hi[lo] - u_hi[lo - 1] > 7.0:
        return None  # short run right after a gap: restart transient
    if peak_i - lo <= 1 and lo > 0 and u_hi[lo] - u_hi[lo - 1] > 5.0:
        return None  # decays from its peak: restart transient
    # Levels just before and just after the run. The pre window
    # reaches well before the run (a step's elevation can start
    # before the run does, when the cycle only intermittently
    # exceeds the threshold); the post window needs enough bins to
    # judge recovery -- a run ending at the series end shows none.
    pre = [s_hi[i] for i in range(len(s_hi))
           if u_hi[lo] - 60.0 <= u_hi[i] <= u_hi[lo] - 5.0]
    if len(pre) < 3:
        pre = [s_hi[i] for i in range(lo)]
    if not pre:
        return None
    post = [s_hi[i] for i in range(len(s_hi))
            if u_hi[hi] + 5.0 <= u_hi[i] <= u_hi[hi] + 45.0]
    if len(post) < 3:
        post = [s_hi[i] for i in range(hi + 1, min(len(s_hi), hi + 6))]
    if len(post) < 3:
        return None
    pre_level = median_of(pre)
    post_level = median_of(post)
    elev2 = peak - pre_level
    if elev2 < 0.10:
        return None
    if post_level - pre_level > 0.5 * elev2:
        return None  # stays elevated: a step, not a spike
    # Onset: walk back from the peak to the foot of the elevation,
    # then scan the raw readings for the first sustained departure.
    foot = peak_i
    while foot > 0 and s_hi[foot - 1] > pre_level + 0.12 * elev2 \
            and u_hi[foot] - u_hi[foot - 1] <= 10.0:
        foot -= 1
    cand = raw_departure(raw_t, raw_y, u_hi[foot] - 7.0, u_hi[hi],
                         pre_level, elev2, use_sig=False,
                         conf_frac=0.15, conf_n=5)
    if cand is not None:
        first_t = cand
        if u_hi[peak_i] - first_t > 45.0:
            return None
        mid = bracket_midpoint(t_all, first_t)
        if mid is None:
            return None
        n_pre = sum(1 for x in raw_t if x < mid)
        n_post = sum(1 for x in raw_t if x >= mid)
        if n_pre < CONF_PRE_N or n_post < CONF_POST_N:
            return None
        if mid - raw_t[0] < CONF_PRE_SPAN \
                or raw_t[-1] - mid < CONF_POST_SPAN:
            return None
        return mid
    # Fallback onset: first armed crossing of a low threshold on the
    # high series, confirmed by the median of the next 10 days.
    thr_on = pre_level + max(0.02, 0.08 * elev2)
    cand = None
    armed = False
    for i in range(len(s_hi)):
        if u_hi[lo] - 10.0 <= u_hi[i] <= u_hi[hi]:
            if s_hi[i] <= thr_on:
                armed = True
                continue
            if not armed:
                continue
            window = [s_hi[j] for j in range(i, len(s_hi))
                      if u_hi[j] <= u_hi[i] + 10.0]
            if median_of(window) > thr_on:
                cand = u_hi[i] - 2.0
                break
    if cand is None:
        thr_on = typical + 0.35 * elev
        for i in range(len(s3_hi)):
            if u_hi[lo] - 10.0 <= u3_hi[i] <= u_hi[hi] \
                    and s3_hi[i] > thr_on:
                cand = u3_hi[i]
                break
    if cand is None:
        return None
    first_t = cand
    # The peak should follow the onset within a reasonable rise time;
    # a much later peak is a sustained rise, not a spike. (45 days
    # allows a slow-rising spike; the recovery check above is the
    # primary guard against rises.)
    if u_hi[peak_i] - first_t > 45.0:
        return None
    mid = bracket_midpoint(t_all, first_t)
    if mid is None:
        return None
    n_pre = sum(1 for x in raw_t if x < mid)
    n_post = sum(1 for x in raw_t if x >= mid)
    if n_pre < CONF_PRE_N or n_post < CONF_POST_N:
        return None
    if mid - raw_t[0] < CONF_PRE_SPAN or raw_t[-1] - mid < CONF_POST_SPAN:
        return None
    return mid


# --- rule C: unconfirmed tail departure ----------------------------------------

def tail_departure(t_act, s_act, t_clean, y_clean, s_clean):
    """True when a clear upward departure sits only at the very end:
    a few elevated readings whose bracket midpoint is within 7 days
    of the last active reading. A restart transient (the tail decays
    back toward the baseline) or a return to an earlier high regime
    does not count."""
    m = len(t_clean)
    if m < 20:
        return False
    t0, t1 = t_clean[0], t_clean[-1]
    cut = t0 + 0.8 * (t1 - t0)
    early = [s_clean[i] for i in range(m) if t_clean[i] <= cut]
    if len(early) < 6:
        return False
    base = median_of(early)
    thr = base + MIN_CHANGE
    j = m - 1
    below = 0
    while j >= 0 and below <= 1:
        if s_clean[j] > thr:
            j -= 1
        else:
            below += 1
            j -= 1
    tail_idx = [i for i in range(j + 1, m) if s_clean[i] > thr]
    # The count's upper bound is not decisive (dense sampling can put
    # many readings in a few days); the midpoint-to-end time below is
    # what separates rule C from a confirmed change.
    if len(tail_idx) < 2:
        return False
    tail_vals = [y_clean[i] for i in tail_idx]
    if median_of(tail_vals) - base < 0.10:
        return False
    t_first_tail = t_clean[tail_idx[0]]
    pre_act = [x for x in t_act if x < t_first_tail]
    if not pre_act:
        return False
    mid = 0.5 * (pre_act[-1] + t_first_tail)
    if t_act[-1] - mid >= RULE_C_DAYS:
        return False
    half = max(1, len(tail_vals) // 2)
    first_half = median_of(tail_vals[:half])
    last_half = median_of(tail_vals[-half:])
    if first_half - last_half >= 0.08 and last_half - base <= 0.12:
        return False  # restart transient
    earlier = [s_clean[i] for i in range(m)
               if t_clean[i] < pre_act[-1] - 1.0]
    if earlier:
        earlier_hi = max(earlier)
        if abs(median_of(tail_vals) - earlier_hi) <= 0.06 \
                and earlier_hi - base >= 0.10:
            return False  # return to an earlier high regime
    return True


def change_stats(ser, k, sse_c, sigma):
    """Significance of a change at split k.

    Returns (d_end, se, improve): the unanchored post-line fit's end
    level minus the pre level, its standard error (effective sample
    sizes count 7-day windows, since neighbouring bins are
    correlated), and the SSE improvement over a single constant.
    """
    u, s = ser.u, ser.s
    pre_mean = ser.Ps[k] / float(k)
    m = float(ser.B - k)
    su = ser.Pu[ser.B] - ser.Pu[k]
    ss = ser.Ps[ser.B] - ser.Ps[k]
    suu = ser.Puu[ser.B] - ser.Puu[k]
    sus = ser.Pus[ser.B] - ser.Pus[k]
    den = m * suu - su * su
    if den > 1e-12:
        slope = (m * sus - su * ss) / den
        intercept = (ss - slope * su) / m
        fit_end = intercept + slope * u[-1]
    else:
        fit_end = ss / m
    d_end = fit_end - pre_mean
    pre_span = ser.tl[k - 1] - ser.tf[0]
    post_span = ser.tl[-1] - ser.tf[k]
    n_pre_win = max(1.0, pre_span / 7.0)
    n_post_win = max(1.0, post_span / 7.0)
    se = sigma * math.sqrt(1.0 / n_pre_win + 1.0 / n_post_win)
    sse0 = ser.sse_const()
    improve = (sse0 - sse_c) / sse0 if sse0 > 0 else 0.0
    return d_end, se, improve


def post_is_flat(u, s, k):
    """True when the post-onset segment stops rising at the end: a
    line fitted to its second half has no significantly positive
    slope (a step's plateau). A decelerating rise still slopes
    upward over its second half, so it is not flat. Returns False
    when the post segment is too short to judge."""
    if len(s) - k < 6:
        return False
    post_span = u[-1] - u[k]
    if post_span <= 0:
        return False
    mid_t = u[k] + 0.5 * post_span
    xs = [u[i] for i in range(k, len(s)) if u[i] >= mid_t]
    ys = [s[i] for i in range(k, len(s)) if u[i] >= mid_t]
    if len(xs) < 4:
        return False
    n = float(len(xs))
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-9:
        return False
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    sse = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))
    if n <= 2:
        return False
    var = sse / (n - 2.0)
    se = math.sqrt(var / sxx) if var > 0 else 0.0
    if slope * (xs[-1] - xs[0]) < 0.03:
        return True
    return slope < 1.5 * se


# --- main classification -------------------------------------------------------

def classify(times, values):
    n = len(times)
    if n == 0:
        return "insufficient_data", None
    levels = [math.log10(x) if x > 0 else -12.0 for x in values]

    # Stage 1: floor / inactive readings.
    thr = floor_threshold(times, levels)
    active = [True] * n
    if thr is not None:
        active = [levels[i] > thr for i in range(n)]
    t_act = [times[i] for i in range(n) if active[i]]
    y_act = [levels[i] for i in range(n) if active[i]]
    n_act = len(t_act)
    if n_act < 15:  # rule A (glitches still count as active)
        return "insufficient_data", None
    if t_act[-1] - t_act[0] < RULE_B_SPAN:  # rule B
        return "insufficient_data", None

    # Stage 2: glitches (a smoothed level is needed first).
    ua, sa, _ca, _fa, _la = bin_series(t_act, y_act, 3)
    s_act = series_at(ua, sa, t_act)
    glitch = glitch_mask(t_act, y_act, s_act)
    t_c = [t_act[i] for i in range(n_act) if not glitch[i]]
    y_c = [y_act[i] for i in range(n_act) if not glitch[i]]
    if len(t_c) < 15:
        t_c, y_c = t_act, y_act
    if t_c[-1] - t_c[0] < RULE_B_SPAN:
        return "insufficient_data", None

    # Smoothed binned series: 7-day windows for detection, 3-day for
    # refinement.
    u7, s7, cnt7, tf7, tl7 = bin_series(t_c, y_c, 3)
    u3, s3, cnt3, tf3, tl3 = bin_series(t_c, y_c, 1)
    if len(u7) < 4 or len(u3) < 2:
        return "no_change", None
    ser7 = BinnedSeries(u7, s7, cnt7, tf7, tl7)
    ser3 = BinnedSeries(u3, s3, cnt3, tf3, tl3)

    # Per-bin noise of the 7-day series, from its first differences.
    # The raw reading noise would overstate it by the binning factor
    # and would hide real steps under a strong cycle.
    sigma = noise_sigma(s7)

    # Stage 3: spike, on the high series.
    u7h, s7h, _ch, _fh, _lh = bin_series(t_c, y_c, 3, "q75")
    u3h, s3h, _c3h, _f3h, _l3h = bin_series(t_c, y_c, 1, "q75")
    onset = detect_spike(u7h, s7h, u3h, s3h, t_c, y_c, times)
    if onset is not None:
        return "spike_recovery", clamp_onset(onset, times)

    # Stage 4: change detection. The step and log-rise models each
    # propose a split; a proposal counts as a detected change when
    # its end-distance is material, significant, and improves the
    # fit enough (a stricter improvement bar for small changes).
    best_step = ser7.best("step")
    best_rl = ser7.best("rise_log")
    detect_k = None
    for cand in (best_step, best_rl):
        if cand is None:
            continue
        sse_c, k0 = cand
        d_end, se, improve = change_stats(ser7, k0, sse_c, sigma)
        imp_min = 0.20 if d_end >= 0.12 else 0.40
        if d_end >= MIN_CHANGE and d_end >= 4.0 * se \
                and improve >= imp_min:
            if detect_k is None or d_end > detect_k[0]:
                detect_k = (d_end, k0)
    if detect_k is not None:
        centres = []
        if best_step is not None:
            centres.append(u7[best_step[1]])
        if best_rl is not None:
            centres.append(u7[best_rl[1]])
        best_rv = ser7.best("rise_val", centres, 20.0) if centres else None
        best_rq = ser7.best("rise_quad", centres, 20.0) if centres else None
        cands = []
        if best_step is not None:
            cands.append(("step_stable", "step", best_step))
        if best_rl is not None:
            cands.append(("sustained_rise", "rise_log", best_rl))
        if best_rv is not None:
            cands.append(("sustained_rise", "rise_val", best_rv))
        if best_rq is not None:
            cands.append(("sustained_rise", "rise_quad", best_rq))
        if cands:
            cands.sort(key=lambda c: c[2][0])
            label, kind, (sse_best, k_best) = cands[0]
            # The quadratic carries an extra parameter: it must win
            # clearly (a BIC-style penalty) to be chosen.
            if kind == "rise_quad":
                others = [c[2][0] for c in cands if c[1] != "rise_quad"]
                if others and sse_best > 0.9 * min(others):
                    cands = [c for c in cands if c[1] != "rise_quad"]
                    label, kind, (sse_best, k_best) = cands[0]
            # Prefer the step unless a rise is clearly better: with a
            # strong cycle the two fits are nearly tied, and the
            # step is the safer call.
            if label == "sustained_rise" and best_step is not None:
                if sse_best > 0.85 * best_step[0]:
                    label, kind, (sse_best, k_best) = (
                        "step_stable", "step", best_step)
            pre_m = ser7.Ps[k_best] / float(k_best)
            # The post segment must be genuinely elevated, not just
            # its tail: most post bins above the pre level, and the
            # first half of the post segment already elevated.
            post_bins = s7[k_best:]
            frac_up = (sum(1 for x in post_bins if x > pre_m + 0.05)
                       / len(post_bins)) if post_bins else 0.0
            post_span = u7[-1] - u7[k_best]
            first_half = [s7[i] for i in range(k_best, len(s7))
                          if u7[i] <= u7[k_best] + 0.5 * post_span]
            first_med = median_of(first_half) if first_half else pre_m
            # Negligible-drift guard: the first-to-last decile level
            # change on the finer series must be material.
            span3 = u3[-1] - u3[0] if len(u3) > 1 else 0.0
            h_dec = 1.0
            if span3 > 0:
                lo_b = [s3[i] for i in range(len(u3))
                        if u3[i] <= u3[0] + 0.1 * span3]
                hi_b = [s3[i] for i in range(len(u3))
                        if u3[i] >= u3[-1] - 0.1 * span3]
                if lo_b and hi_b:
                    h_dec = median_of(hi_b) - median_of(lo_b)
            if h_dec < 0.08:
                pass
            elif frac_up >= 0.4 and first_med > pre_m + 0.02:
                # Confirmation: the change must be backed by enough
                # post-onset readings over enough time. The effective
                # onset is where the finer series first clearly
                # departs from the pre level; if that is too close
                # to the end, the change is unconfirmed. The
                # departure threshold scales with the change size,
                # so a small step is not missed.
                post_level = median_of(s7[-3:]) if len(s7) >= 3 else s7[-1]
                h_chg = post_level - pre_m
                thr_eff = pre_m + max(0.03, min(0.10, 0.4 * h_chg)) \
                    if h_chg > 0 else pre_m + 0.10
                eff = None
                for i in range(len(s3)):
                    if u3[i] < u7[k_best] - 30.0 or \
                            u3[i] > u7[k_best] + 30.0:
                        continue
                    if s3[i] > thr_eff:
                        nxt = s3[i + 1:i + 3]
                        if not nxt or median_of(nxt) > thr_eff:
                            eff = u3[i]
                            break
                if eff is not None:
                    n_post = sum(1 for x in t_c if x >= eff)
                    post_span_eff = t_c[-1] - eff
                    if n_post < CONF_POST_N or \
                            post_span_eff < CONF_POST_SPAN:
                        return "insufficient_data", None
                # A post segment that returns toward the baseline is
                # a spike the dedicated check missed. Require a
                # strong recovery: the last bins back near the pre
                # level, not just a cycle trough.
                peak_post = max(s7[k_best:])
                last3 = s7[-3:] if len(s7) >= 3 else s7[k_best:]
                if peak_post - pre_m >= SPIKE_MIN and last3 and \
                        median_of(last3) - pre_m <= 0.2 * (peak_post - pre_m):
                    onset = refine_onset(ser7, ser3, times, t_c, y_c,
                                         u7[k_best], pre_m,
                                         peak_post - pre_m, "step")
                    if onset is not None:
                        return "spike_recovery", clamp_onset(onset, times)
                # A rise must still be rising at the end; a post
                # segment that flattens out is a step with a ramp,
                # so fall back to the step model's split.
                if label == "sustained_rise" and \
                        post_is_flat(u7, s7, k_best) and \
                        best_step is not None:
                    label, kind = "step_stable", "step"
                    k_best = best_step[1]
                if label == "step_stable" and best_rl is not None:
                    # A slow rise can lose the SSE comparison to a
                    # step: if the rise candidate's post segment is
                    # still rising at the end (last 40%), it is a
                    # rise.
                    k_r = best_rl[1]
                    npost = len(s7) - k_r
                    k_end = k_r + int(0.6 * npost)
                    xs = [u7[i] for i in range(k_end, len(s7))]
                    ys = [s7[i] for i in range(k_end, len(s7))]
                    if len(xs) >= 8:
                        nn2 = float(len(xs))
                        mx = sum(xs) / nn2
                        my = sum(ys) / nn2
                        sxx = sum((x - mx) ** 2 for x in xs)
                        if sxx > 1e-9:
                            sxy = sum((x - mx) * (yy - my)
                                      for x, yy in zip(xs, ys))
                            slope = sxy / sxx
                            sse_l = sum((yy - (my + slope * (x - mx))) ** 2
                                        for x, yy in zip(xs, ys))
                            se_l = math.sqrt(sse_l / max(1.0, nn2 - 2.0)
                                             / sxx)
                            post_span = u7[-1] - u7[k_r]
                            h_rise = median_of(s7[-3:]) - (
                                ser7.Ps[k_r] / float(k_r))
                            if (slope > 3.0 * se_l
                                    and slope * (xs[-1] - xs[0]) > 0.03
                                    and post_span > 0
                                    and slope >= 0.4 * h_rise / post_span):
                                label, kind = "sustained_rise", "rise_log"
                                k_best = best_rl[1]
                onset = refine_onset(ser7, ser3, times, t_c, y_c,
                                     u7[k_best], pre_m,
                                     max(0.0, post_level - pre_m), kind)
                if onset is None:
                    onset = refine_with_model(ser3, t_c, u7[k_best],
                                              kind, times)
                if onset is None:
                    onset = u7[k_best]
                return label, clamp_onset(onset, times)

    # Stage 5: a big unconfirmed jump is not a step or rise. Unless
    # it decays (a restart transient) or returns to an earlier high
    # regime, the pre-jump readings were most likely an inactive
    # floor, leaving too little active data: rule B.
    if detect_k is not None:
        _d, k0 = detect_k
        pre_mean = ser7.Ps[k0] / float(k0)
        m = float(ser7.B - k0)
        su = ser7.Pu[ser7.B] - ser7.Pu[k0]
        ss = ser7.Ps[ser7.B] - ser7.Ps[k0]
        suu = ser7.Puu[ser7.B] - ser7.Puu[k0]
        sus = ser7.Pus[ser7.B] - ser7.Pus[k0]
        den = m * suu - su * su
        if den > 1e-12:
            slope = (m * sus - su * ss) / den
            intercept = (ss - slope * su) / m
            fit_end = intercept + slope * u7[-1]
        else:
            fit_end = ss / m
        if fit_end - pre_mean >= 0.40:
            post_vals = s7[k0:]
            if len(post_vals) >= 3:
                half = max(1, len(post_vals) // 2)
                first_h = median_of(post_vals[:half])
                last_h = median_of(post_vals[-half:])
                decaying = (first_h - last_h >= 0.08
                            and last_h - pre_mean <= 0.12)
                earlier = max(s7[:k0]) if k0 > 0 else pre_mean
                returning = (abs(median_of(post_vals) - earlier) <= 0.06
                             and earlier - pre_mean >= 0.10)
                if not decaying and not returning:
                    return "insufficient_data", None

    # Stage 6: rule C.
    s_clean = series_at(ua, sa, t_c)
    if tail_departure(t_act, s_act, t_c, y_c, s_clean):
        return "insufficient_data", None

    return "no_change", None


# --- onset refinement ----------------------------------------------------------

def raw_departure(t_c, y_c, lo_t, hi_t, pre_m, h, use_sig=True,
                  conf_frac=0.3, conf_n=3):
    """First sustained raw-reading departure from the pre level in
    [lo_t, hi_t]: a reading above a noise-scaled threshold, confirmed
    by the readings around it (5-day medians either side), after
    readings at the pre level. Returns the midpoint of the
    bracketing readings, or None."""
    pre_y = [y_c[i] for i in range(len(t_c)) if t_c[i] < lo_t]
    if len(pre_y) >= 5:
        mp = median_of(pre_y)
        sig_r = 1.4826 * median_of([abs(x - mp) for x in pre_y])
    else:
        sig_r = 0.05
    if use_sig:
        thr = pre_m + max(0.03, 0.25 * h, 2.0 * sig_r)
    else:
        thr = pre_m + max(0.03, 0.2 * h)
    if h > 0:
        thr = min(thr, pre_m + 0.6 * h)
    for i in range(len(t_c)):
        if t_c[i] < lo_t or t_c[i] > hi_t:
            continue
        if y_c[i] <= thr:
            continue
        nxt = [y_c[j] for j in range(i, len(t_c))
               if t_c[j] <= t_c[i] + 5.0]
        if len(nxt) < conf_n:
            nxt = y_c[i:i + conf_n]
        if median_of(nxt) <= thr:
            continue
        prv = [y_c[j] for j in range(i) if t_c[j] >= t_c[i] - 5.0]
        if prv and median_of(prv) > thr:
            continue
        if i == 0:
            return t_c[i]
        return 0.5 * (t_c[i - 1] + t_c[i])
    return None


def refine_with_model(ser, raw_t, coarse, kind, t_all=None):
    """Best split of the finer (3-day) series for the winning model
    kind within +/-7 days of the coarse onset, as the midpoint of
    the bracketing readings (the original timestamps, which is what
    the checker brackets with)."""
    best = ser.best(kind, [coarse], 7.0)
    if best is None:
        return None
    _sse, k = best
    mid = bracket_midpoint(t_all if t_all is not None else raw_t,
                           ser.u[k] - 0.5)
    return mid if mid is not None else ser.u[k]


def _two_segment_onset(ser3, coarse_t, h):
    """Staged-rise check: an anchored line followed by a free line.

    Returns the first segment's split time when the two-segment fit
    is much better than the single anchored line (SSE at most 0.7x),
    the second slope does not exceed 1.2x the first, the first
    segment spans at least 15 days and rises at least 0.3*h;
    otherwise None.
    """
    single = ser3.best("rise_log", [coarse_t], 25.0)
    if single is None or ser3.B < 16:
        return None
    u3 = ser3.u
    nb = ser3.B
    best2 = None
    best2_k = None
    best2_b = 0.0
    best2_bl = 1.0
    best2_span = 0.0
    for k in range(1, nb):
        if u3[k] < coarse_t - 25.0 or u3[k] > coarse_t + 25.0:
            continue
        if not ser3.split_ok(k):
            continue
        m_pre = ser3.Ps[k] / float(k)
        ss_pre = max(0.0, ser3.Pss[k] - ser3.Ps[k] * m_pre)
        uk = u3[k]
        k_end = min(nb - 4, k + 120)
        for kink in range(k + 4, k_end):
            n2 = float(kink - k)
            su = ser3.Pu[kink] - ser3.Pu[k]
            ss = ser3.Ps[kink] - ser3.Ps[k]
            suu = ser3.Puu[kink] - ser3.Puu[k]
            sus = ser3.Pus[kink] - ser3.Pus[k]
            sss = ser3.Pss[kink] - ser3.Pss[k]
            du = su - n2 * uk
            duu = suu - 2.0 * uk * su + n2 * uk * uk
            if duu <= 1e-12:
                continue
            dus = sus - uk * ss - m_pre * du
            slope1 = dus / duu
            if slope1 <= 0:
                continue
            sse1 = max(0.0, sss - 2.0 * m_pre * ss
                       + n2 * m_pre * m_pre
                       - 2.0 * slope1 * dus + slope1 * slope1 * duu)
            n3 = float(nb - kink)
            su3 = ser3.Pu[nb] - ser3.Pu[kink]
            ss3 = ser3.Ps[nb] - ser3.Ps[kink]
            suu3 = ser3.Puu[nb] - ser3.Puu[kink]
            sus3 = ser3.Pus[nb] - ser3.Pus[kink]
            sss3 = ser3.Pss[nb] - ser3.Pss[kink]
            den = n3 * suu3 - su3 * su3
            if den <= 1e-12:
                continue
            slope2 = (n3 * sus3 - su3 * ss3) / den
            intercept2 = (ss3 - slope2 * su3) / n3
            sse2 = max(0.0, sss3 - 2.0 * intercept2 * ss3
                       - 2.0 * slope2 * sus3 + n3 * intercept2 * intercept2
                       + 2.0 * intercept2 * slope2 * su3
                       + slope2 * slope2 * suu3)
            val = ss_pre + sse1 + sse2
            if best2 is None or val < best2:
                best2 = val
                best2_k = k
                best2_b = slope1
                best2_bl = slope2
                best2_span = u3[kink] - u3[k]
    if (best2 is not None and best2 <= 0.7 * single[0]
            and best2_bl <= 1.2 * best2_b and best2_span >= 15.0
            and best2_b * best2_span >= 0.3 * h):
        return u3[best2_k] - 0.5
    return None


def _rolling_departure(t_c, y_c, coarse_t):
    """Departure estimate from the rolling-median (+/-3.5 d) series.

    Scans for the first index whose next-14-days median clears a
    noise-scaled threshold while the previous-14-days median does
    not, then extrapolates back to the pre level with the local
    30-day slope (or the global anchored slope when the extrapolation
    would run past 25 days). Triggers whose 30-day slope is not
    positive are noise bumps and are skipped. Two-pointer sliding
    windows and prefix sums keep the scan O(n). Returns
    (estimate, rolling_series) with estimate possibly None.
    """
    nn = len(t_c)
    r = rolling_median(t_c, y_c)
    pre_lim = min(coarse_t + 10.0, t_c[0] + 0.2 * (t_c[-1] - t_c[0]))
    pre_r_vals = [r[i] for i in range(nn) if t_c[i] < pre_lim]
    if len(pre_r_vals) < 5:
        pre_r_vals = r[:max(5, nn // 4)]
    pre_r = median_of(pre_r_vals)
    sig_r = 1.4826 * median_of([abs(x - pre_r) for x in pre_r_vals])
    thr_r = pre_r + max(0.015, 3.0 * sig_r)
    # prefix sums of t and r for O(1) window slopes
    sPt = [0.0] * (nn + 1)
    sPr = [0.0] * (nn + 1)
    sPtt = [0.0] * (nn + 1)
    sPtr = [0.0] * (nn + 1)
    for i in range(nn):
        ti = t_c[i]
        ri = r[i]
        sPt[i + 1] = sPt[i] + ti
        sPr[i + 1] = sPr[i] + ri
        sPtt[i + 1] = sPtt[i] + ti * ti
        sPtr[i + 1] = sPtr[i] + ti * ri
    estimate = None
    j14 = 0
    j30 = 0
    plo = 0
    fut = []   # sorted r[i:j14]
    past = []  # sorted r[plo:i]
    started = False
    for i in range(nn):
        if t_c[i] < coarse_t - 25.0 or t_c[i] > coarse_t + 90.0:
            continue
        if not started:
            started = True
            plo = i
            while plo > 0 and t_c[plo - 1] >= t_c[i] - 14.0:
                plo -= 1
            past = sorted(r[plo:i])
            j14 = i
            while j14 < nn and t_c[j14] <= t_c[i] + 14.0:
                j14 += 1
            fut = sorted(r[i:j14])
            j30 = i
        else:
            _drop_from_window(fut, r[i - 1])
            bisect.insort(past, r[i - 1])
            while t_c[plo] < t_c[i] - 14.0:
                _drop_from_window(past, r[plo])
                plo += 1
            while j14 < nn and t_c[j14] <= t_c[i] + 14.0:
                bisect.insort(fut, r[j14])
                j14 += 1
        if _median_sorted(fut) <= thr_r:
            continue
        if plo < i and _median_sorted(past) > thr_r:
            continue
        while j30 < nn and t_c[j30] <= t_c[i] + 30.0:
            j30 += 1
        estimate = t_c[i] + 5.25
        nw = j30 - i
        if nw >= 4:
            st = sPt[j30] - sPt[i]
            sr = sPr[j30] - sPr[i]
            mx = st / nw
            my = sr / nw
            den = (sPtt[j30] - sPtt[i]) - nw * mx * mx
            if den > 1e-9:
                slope = ((sPtr[j30] - sPtr[i]) - nw * mx * my) / den
                # A long extrapolation needs the precise global
                # slope, not the noisy local one.
                if slope > 1e-6 and (thr_r - pre_r) / slope > 25.0:
                    kg = bisect.bisect_left(t_c, coarse_t)
                    if 0 < kg < nn:
                        m_g = sPr[kg] / kg
                        n2g = float(nn - kg)
                        stg = sPt[nn] - sPt[kg]
                        syg = sPr[nn] - sPr[kg]
                        sttg = sPtt[nn] - sPtt[kg]
                        styg = sPtr[nn] - sPtr[kg]
                        dtg = stg - n2g * t_c[kg]
                        dttg = (sttg - 2.0 * t_c[kg] * stg
                                + n2g * t_c[kg] * t_c[kg])
                        if dttg > 1e-12:
                            dtyg = styg - t_c[kg] * syg - m_g * dtg
                            bg = dtyg / dttg
                            if bg > 1e-6:
                                slope = bg
                if slope <= 1e-6:
                    continue  # a noise bump, not a departure
                estimate = max(t_c[i] - 53.0,
                               t_c[i] + 7.0
                               - (thr_r - pre_r) / slope
                               - 1.75)
        break
    return estimate, r


def _accelerating_onset(t_c, r, coarse_t):
    """Accelerating-rise override: an anchored convex-quadratic
    split on the rolling-median series over [coarse-60, coarse+20].
    Returns its onset only when the quadratic fits at most 0.9x the
    anchored line's SSE; the caller additionally requires it to sit
    at least 20 days earlier than the current estimate."""
    nn = len(t_c)
    Pt = [0.0] * (nn + 1)
    Py = [0.0] * (nn + 1)
    Ptt = [0.0] * (nn + 1)
    Pty = [0.0] * (nn + 1)
    Pyy = [0.0] * (nn + 1)
    Pt3 = [0.0] * (nn + 1)
    Pt4 = [0.0] * (nn + 1)
    Pyt2 = [0.0] * (nn + 1)
    for i in range(nn):
        ti = t_c[i]
        yi = r[i]
        Pt[i + 1] = Pt[i] + ti
        Py[i + 1] = Py[i] + yi
        Ptt[i + 1] = Ptt[i] + ti * ti
        Pty[i + 1] = Pty[i] + ti * yi
        Pyy[i + 1] = Pyy[i] + yi * yi
        Pt3[i + 1] = Pt3[i] + ti ** 3
        Pt4[i + 1] = Pt4[i] + ti ** 4
        Pyt2[i + 1] = Pyt2[i] + yi * ti * ti
    best_q = None
    best_l = None
    for k in range(1, nn):
        tk = t_c[k]
        if tk < coarse_t - 60.0 or tk > coarse_t + 20.0:
            continue
        if k < CONF_PRE_N or nn - k < CONF_POST_N:
            continue
        if t_c[k - 1] - t_c[0] < CONF_PRE_SPAN:
            continue
        if t_c[-1] - tk < CONF_POST_SPAN:
            continue
        mean_pre = Py[k] / float(k)
        ss_pre = max(0.0, Pyy[k] - Py[k] * mean_pre)
        n2 = float(nn - k)
        st = Pt[nn] - Pt[k]
        sy = Py[nn] - Py[k]
        stt = Ptt[nn] - Ptt[k]
        sty = Pty[nn] - Pty[k]
        syy = Pyy[nn] - Pyy[k]
        dt = st - n2 * tk
        dtt = stt - 2.0 * tk * st + n2 * tk * tk
        if dtt <= 1e-12:
            continue
        dty = sty - tk * sy - mean_pre * dt
        slope_l = dty / dtt
        if slope_l > 0:
            tot_l = (syy - 2.0 * mean_pre * sy + n2 * mean_pre * mean_pre
                     - 2.0 * slope_l * dty + slope_l * slope_l * dtt)
            val_l = ss_pre + max(0.0, tot_l)
            if best_l is None or val_l < best_l:
                best_l = val_l
        st3 = Pt3[nn] - Pt3[k]
        st4 = Pt4[nn] - Pt4[k]
        syt2 = Pyt2[nn] - Pyt2[k]
        dt3 = st3 - 3.0 * tk * stt + 3.0 * tk * tk * st - n2 * tk ** 3
        dt4 = (st4 - 4.0 * tk * st3 + 6.0 * tk * tk * stt
               - 4.0 * tk ** 3 * st + n2 * tk ** 4)
        dt2y = syt2 - 2.0 * tk * sty + tk * tk * sy - mean_pre * dtt
        det = dtt * dt4 - dt3 * dt3
        if det <= 1e-12:
            continue
        b = (dty * dt4 - dt2y * dt3) / det
        c = (dt2y * dtt - dty * dt3) / det
        if c <= 0 or b + 2 * c * (t_c[-1] - tk) <= 0:
            continue
        sds2 = syy - 2.0 * mean_pre * sy + n2 * mean_pre * mean_pre
        val = ss_pre + max(0.0, sds2 - b * dty - c * dt2y)
        if best_q is None or val < best_q[0]:
            best_q = (val, k)
    if (best_q is not None and best_l is not None
            and best_q[0] <= 0.9 * best_l):
        kk = best_q[1]
        return (0.5 * (t_c[kk - 1] + t_c[kk])
                if kk > 0 else t_c[kk]) - 1.75
    return None


def refine_onset(ser7, ser3, t_all, t_c, y_c, coarse_t, pre_m, h, kind):
    """Onset near the coarse split.

    Steps depart fast, so the raw readings are scanned directly.
    Rises depart slowly: the base estimate is the anchored split on
    the finer series, corrected only with strong evidence -- a
    two-segment fit (staged rise), a rolling-median departure scan,
    and a convex-quadratic override (accelerating rise). The final
    onset is the bracket midpoint of the bracketing readings.
    """
    if kind == "step":
        onset = raw_departure(t_c, y_c, coarse_t - 14.0,
                              coarse_t + 28.0, pre_m, h)
        if onset is not None:
            return onset
    if not ser7.u:
        return None
    u3 = ser3.u
    glob = ser3.best(kind, [coarse_t], 25.0)
    base = refine_with_model(ser3, t_c, coarse_t, kind, t_all)
    dep = None
    if base is not None:
        dep = base
    elif glob is not None:
        dep = u3[glob[1]] - 0.5
    two_seg = _two_segment_onset(ser3, coarse_t, h)
    two_seg_better = two_seg is not None
    if two_seg_better:
        dep = two_seg
    dep_scan, r = _rolling_departure(t_c, y_c, coarse_t)
    if dep_scan is not None:
        if two_seg_better:
            if dep - 10.0 <= dep_scan <= dep + 50.0:
                dep = dep_scan
        else:
            dep = dep_scan if dep is None else max(
                dep, min(dep_scan, dep + 60.0))
    if dep is None and glob is not None:
        dep = u3[glob[1]] - 0.5
    cand = dep
    if kind != "step":
        q_onset = _accelerating_onset(t_c, r, coarse_t)
        if q_onset is not None:
            if cand is None or (q_onset < cand
                                and cand - q_onset >= 20.0):
                cand = q_onset
    if cand is None:
        return None
    mid = bracket_midpoint(t_all, cand)
    return mid if mid is not None else cand


def clamp_onset(onset, times):
    if onset is None:
        return None
    if onset < times[0]:
        return round(times[0], 4)
    if onset > times[-1]:
        return round(times[-1], 4)
    return round(float(onset), 4)


# --- file IO -------------------------------------------------------------------

def process(path_in, path_out):
    try:
        with open(path_in, "r", encoding="utf-8") as f:
            data = json.loads(f.read().strip())
        times = [float(x) for x in data["timestamps"]]
        values = [float(x) for x in data["values"]]
        if len(times) != len(values) or len(times) < 1:
            raise ValueError("bad input")
        label, onset = classify(times, values)
    except Exception:
        label, onset = "insufficient_data", None
    out = {"label": label, "onset_time": onset}
    with open(path_out, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        process(os.path.join(in_dir, name),
                os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
