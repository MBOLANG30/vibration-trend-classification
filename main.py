#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one UTF-8 JSON line per `.in` file in MAKEFUN_INPUT_DIR
(default `/input`): {"timestamps": [...], "values": [...]}.
Writes one UTF-8 JSON line per `.out` file in MAKEFUN_OUTPUT_DIR
(default `/output`) with the same stem:
{"label": <label>, "onset_time": <number | null>}.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Semantics follow the competition rules:

* Active readings exclude low floor readings logged during inactive
  periods.  Glitches (isolated spikes) count as active timestamps but
  are dropped from level estimation.
* Rule A: fewer than 15 active readings -> insufficient_data.
* Rule B: active span under 14 days -> insufficient_data.
* Rule C: a clear upward departure only at the very end, with 2 to 5
  elevated active readings and the last active time less than 7 days
  after the midpoint between the last pre-departure active time and
  the first elevated tail time -> insufficient_data.
* A confirmed change needs >= 6 readings spanning >= 10 days before
  onset and >= 7 readings spanning >= 14 days at/after onset.
* A spike must show elevation and recovery; a rise keeps rising
  through the end; a step settles on a new plateau.

Method: work in log space (amplitudes are multiplicative).  Detect the
floor cluster with a gap-based split of the sorted log values,
validated by time interleaving; drop isolated glitches; aggregate
into 1-day bins; smooth gap-aware; scan every bin as a candidate
onset with a two-window (short/long) level-shift test; then classify
the best candidate by its post-onset shape and refine the onset (a
segmented median fit for steps, a high-threshold crossing for rises,
first sustained exceedance for spikes).

Python 3.13 standard library only.  Deterministic: the same input
bytes always produce the same output bytes.
"""

import json
import math
import os
import sys
from bisect import bisect_left, bisect_right

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)


def med(xs):
    s = sorted(xs)
    m = len(s)
    if m == 0:
        return 0.0
    if m % 2:
        return s[m // 2]
    return 0.5 * (s[m // 2 - 1] + s[m // 2])


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def mad_sigma(xs):
    if not xs:
        return 0.0
    c = med(xs)
    return 1.4826 * med([abs(x - c) for x in xs])


def linfit(xs, ys):
    """Least-squares y = a + b*x.  Returns (b, a)."""
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    mx = mean(xs)
    my = mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0, my
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    return b, my - b * mx


def detect_floor(t, y):
    """Flag low floor readings logged during inactive periods.

    The floor cluster sits below the active levels, separated by a
    gap in the sorted log values.  A split counts as floor when:
    * its readings are interleaved in time with the higher readings
      (floor logged among active ones) and form a real minority
      cluster (>= 8% of readings), or
    * the higher group is a short late burst (span < 14 days) after
      a long low stretch -- an inactive period followed by a restart
      whose active span is too short to judge, or
    * the gap is very large, the low group is tight and a small
      minority (a couple of stray floor readings).
    A clean time split with a long upper span is a real step, not
    floor, so it is left alone.
    """
    n = len(t)
    order = sorted(range(n), key=lambda k: y[k])
    sy = [y[k] for k in order]
    best = None
    for j in range(1, n):
        low_n = j + 1
        if low_n < 2 or low_n > int(0.6 * n):
            continue
        gap = sy[j + 1] - sy[j] if j + 1 < n else 0.0
        if gap >= 0.35 and (best is None or gap > best[0]):
            best = (gap, j)
    if best is None:
        return [False] * n
    gap, j = best
    low_idx = set(order[:j + 1])
    low_t = [t[k] for k in low_idx]
    high_t = [t[k] for k in range(n) if k not in low_idx]
    low_y = [y[k] for k in low_idx]
    n_low_after = sum(1 for x in low_t if x > min(high_t) + 2.0)
    n_high_before = sum(1 for x in high_t if x < max(low_t) - 2.0)
    interleaved = (n_low_after >= 3 and n_high_before >= 3
                   and len(low_idx) >= 0.08 * n)
    upper_span = max(high_t) - min(high_t)
    lower_span = max(low_t) - min(low_t)
    low_std = (sum((x - mean(low_y)) ** 2 for x in low_y)
               / len(low_y)) ** 0.5
    is_floor = (
        interleaved
        or (upper_span < 14.0 and lower_span >= 14.0)
        or (gap >= 2.5 and low_std <= 0.25 and len(low_idx) <= 0.25 * n)
    )
    if not is_floor:
        return [False] * n
    return [k in low_idx for k in range(n)]


def refine_onset_step(bt, sm, cand_t):
    """Onset for a step via a segmented fit: flat median before tau,
    flat median after tau.  The data window reaches 28 days past the
    candidate and the tau grid 14 days past it, so a step hidden
    inside a sampling gap after the last pre-gap reading is still
    found: the fit is flat across the gap, so the median of the tied
    taus lands mid-gap, inside the checker's bracket tolerance.
    If a gap follows the candidate, the window is extended until at
    least 6 bins past the candidate are covered, so the post-step
    bins are actually in the fit."""
    lo = cand_t - 28.0
    hi = cand_t + 28.0
    j_cand = bisect_left(bt, cand_t)
    if j_cand + 6 < len(bt):
        hi = max(hi, bt[j_cand + 6])
    idx = [j for j in range(len(bt)) if lo <= bt[j] <= hi]
    if len(idx) < 6:
        return cand_t
    wt = [bt[j] for j in idx]
    wv = [sm[j] for j in idx]
    best_sse = None
    best_taus = []
    tau = cand_t - 14.0
    while tau <= cand_t + 14.0 + 1e-9:
        pre = [wv[i] for i in range(len(idx)) if wt[i] < tau]
        post = [wv[i] for i in range(len(idx)) if wt[i] >= tau]
        if len(pre) >= 3 and len(post) >= 3:
            pm = med(pre)
            qm = med(post)
            sse = sum((x - pm) ** 2 for x in pre)
            sse += sum((x - qm) ** 2 for x in post)
            if best_sse is None or sse < best_sse - 1e-12:
                best_sse = sse
                best_taus = [tau]
            elif sse <= best_sse * 1.01 + 1e-12:
                best_taus.append(tau)
        tau += 0.5
    if not best_taus:
        return cand_t
    return med(best_taus)


def kink_onset(bt, sm, tk):
    """Onset for a rise via a two-line kink fit: one line for the
    pre-change regime (baseline drift included), one for the
    departure, breakpoint on a 0.5-day grid over [bt[0], tk+30].
    Unlike a level threshold, the kink does not depend on the
    candidate's pre window, so a late candidate (whose pre window
    is already risen) cannot inflate the baseline and shift the
    onset.  The median of the tied breakpoints (within 1% SSE)
    centres the estimate.  Returns None if too few bins.  If a
    sampling gap follows tk, tk+30 may end before the risen data
    resumes; the window is extended until at least 15 bins past tk
    are covered, so the fit actually sees the departure."""
    hi = min(bt[-1], tk + 30.0)
    j_tk = bisect_left(bt, tk)
    if j_tk + 15 < len(bt):
        hi = max(hi, bt[j_tk + 15])
    idx = [j for j in range(len(bt)) if bt[j] <= hi]
    if len(idx) < 12:
        return None
    wt = [bt[j] for j in idx]
    wv = [sm[j] for j in idx]
    best_sse = None
    best_taus = []
    tau = wt[0] + 10.0
    while tau <= wt[-1] - 10.0 + 1e-9:
        pre = [(x, y) for x, y in zip(wt, wv) if x < tau]
        post = [(x, y) for x, y in zip(wt, wv) if x >= tau]
        if len(pre) >= 6 and len(post) >= 6:
            b1, a1 = linfit([p[0] for p in pre], [p[1] for p in pre])
            b2, a2 = linfit([p[0] for p in post], [p[1] for p in post])
            sse = sum((y - (a1 + b1 * x)) ** 2 for x, y in pre)
            sse += sum((y - (a2 + b2 * x)) ** 2 for x, y in post)
            if best_sse is None or sse < best_sse - 1e-12:
                best_sse = sse
                best_taus = [tau]
            elif sse <= best_sse * 1.01 + 1e-12:
                best_taus.append(tau)
        tau += 0.5
    if not best_taus:
        return None
    return med(best_taus)


def threshold_onset(bt, sm, start_j, pre_level, sigma, slope_pre):
    """Onset for a rise: first time the 7-day smoothed level clears
    pre + max(1.25*sigma, 0.09) and stays above pre + max(0.75*sigma,
    0.05) for the next two bins, AND the level keeps climbing faster
    than the pre-window drift.  The slope gate matters: a slow
    baseline drift or a weekly-cycle wiggle can cross the level
    threshold on its own, but only a genuine departure steepens the
    slope above the drift rate.  Interpolated between bins.  Falls
    back to the first plain crossing if no crossing passes the
    slope gate."""
    thr_hi = pre_level + max(1.25 * sigma, 0.09)
    thr_lo = pre_level + max(0.75 * sigma, 0.05)
    gate = max(1.2 * slope_pre, 0.02)
    first_plain = None
    for j in range(max(0, start_j), len(bt)):
        if sm[j] <= thr_hi:
            continue
        nxt = [sm[k] for k in (j + 1, j + 2) if k < len(bt)]
        if not (nxt and all(x > thr_lo for x in nxt)):
            continue
        if first_plain is None:
            first_plain = j
        j7 = bisect_right(bt, bt[j] + 7.0, j)
        if j7 - j >= 3:
            # j7 is the EXCLUSIVE bound from bisect_right: the
            # window is bins [j, j7), never index j7 itself.
            n = j7 - j
            mx = sum(bt[j:j7]) / n
            my = sum(sm[j:j7]) / n
            num = sum((bt[t] - mx) * (sm[t] - my) for t in range(j, j7))
            den = sum((bt[t] - mx) ** 2 for t in range(j, j7))
            fwd = num / den if den > 0 else 0.0
        else:
            fwd = gate  # too few bins ahead: accept
        if fwd >= gate:
            if j == 0:
                return bt[0]
            prev = sm[j - 1]
            if sm[j] - prev <= 0:
                return bt[j]
            if prev >= thr_hi:
                # The level threshold was already crossed before this
                # bin (an earlier crossing failed the slope gate);
                # the departure is underway here, not a bin earlier.
                return bt[j]
            frac = (thr_hi - prev) / (sm[j] - prev)
            frac = min(max(frac, 0.0), 1.0)
            return bt[j - 1] + frac * (bt[j] - bt[j - 1])
    if first_plain is not None:
        j = first_plain
        if j == 0:
            return bt[0]
        prev = sm[j - 1]
        if sm[j] - prev <= 0:
            return bt[j]
        if prev >= thr_hi:
            return bt[j]
        frac = (thr_hi - prev) / (sm[j] - prev)
        frac = min(max(frac, 0.0), 1.0)
        return bt[j - 1] + frac * (bt[j] - bt[j - 1])
    return bt[start_j]


def first_exceedance(bt, sm, start_j, pre_level, sigma):
    """First time the (lightly smoothed) level departs from the
    pre-change level and stays departed: first bin above
    pre + max(1.0*sigma, 0.08) whose next two bins stay above
    pre + max(0.5*sigma, 0.04).  Interpolated between bins, so an
    onset inside a sampling gap lands mid-gap."""
    thr_hi = pre_level + max(1.0 * sigma, 0.08)
    thr_lo = pre_level + max(0.5 * sigma, 0.04)
    for j in range(max(0, start_j), len(bt)):
        if sm[j] <= thr_hi:
            continue
        nxt = [sm[k] for k in (j + 1, j + 2) if k < len(bt)]
        if nxt and all(x > thr_lo for x in nxt):
            if j == 0:
                return bt[0]
            prev = sm[j - 1]
            if sm[j] - prev <= 0:
                return bt[j]
            frac = (thr_hi - prev) / (sm[j] - prev)
            frac = min(max(frac, 0.0), 1.0)
            return bt[j - 1] + frac * (bt[j] - bt[j - 1])
    return bt[start_j]


def rule_c_or_no_change(bt, braw, at, clean, sigma):
    """No confirmed change was found.  Check rule C (insufficient
    data for a tail-only departure) on RAW bin medians; otherwise
    no_change."""
    if not bt:
        return "no_change", None
    j_tail0 = bisect_left(bt, bt[-1] - 7.0)
    base_vals = braw[:j_tail0] if j_tail0 > 0 else braw
    baseline = med(base_vals)
    start_level = med(braw[: max(1, bisect_right(bt, bt[0] + 14.0))])
    thr = baseline + max(0.08, 1.5 * sigma)
    run = []
    j = len(bt) - 1
    while j >= 0 and braw[j] > thr:
        run.append(j)
        j -= 1
    run.reverse()
    if not run:
        return "no_change", None
    t_run0 = bt[run[0]] - 0.5
    t_run1 = bt[run[-1]] + 0.5
    tail_clean = [at[i] for i in range(len(at))
                  if clean[i] and t_run0 <= at[i] <= t_run1]
    if 2 <= len(tail_clean) <= 5:
        tail_level = med([braw[j] for j in run])
        tol = max(0.15, 1.5 * sigma)
        # A return to an earlier high regime does not trigger C.
        if start_level - baseline > tol and abs(tail_level - start_level) < tol:
            return "no_change", None
        act_tail = [x for x in at if t_run0 <= x <= t_run1]
        act_pre = [x for x in at if x < t_run0]
        if act_tail and act_pre:
            mid = 0.5 * (act_pre[-1] + act_tail[0])
            if at[-1] - mid < 7.0:
                return "insufficient_data", None
    return "no_change", None


def classify(t, v):
    pairs = [(float(a), float(b)) for a, b in zip(t, v)
             if math.isfinite(a) and math.isfinite(b) and b > 0.0]
    if len(pairs) < 4:
        return "insufficient_data", None
    pairs.sort(key=lambda p: p[0])
    t = [p[0] for p in pairs]
    y = [math.log(p[1]) for p in pairs]
    n = len(t)

    # ---- floor (inactive) readings: a low cluster far below the
    # active levels, separated by a gap in the sorted log values.
    # See detect_floor for the split rules: interleaving, a short
    # late upper group, or a very large tight gap. ----
    is_floor = detect_floor(t, y)
    act = [i for i in range(n) if not is_floor[i]]
    if len(act) < 15:
        return "insufficient_data", None
    at = [t[i] for i in act]
    ay = [y[i] for i in act]
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    # ---- glitches: isolated readings far from a +-3.5 day moving
    # average, with quiet neighbours.  A real step or a short
    # transient fails the isolation test (its neighbours move too),
    # so only single-reading spikes are dropped. ----
    clean = [True] * len(at)
    ref = [0.0] * len(at)
    j0 = 0
    j1 = 0
    run_sum = 0.0
    run_cnt = 0
    for i in range(len(at)):
        lo = at[i] - 3.5
        hi = at[i] + 3.5
        while j0 < len(at) and at[j0] < lo:
            run_sum -= ay[j0]
            run_cnt -= 1
            j0 += 1
        while j1 < len(at) and at[j1] <= hi:
            run_sum += ay[j1]
            run_cnt += 1
            j1 += 1
        ref[i] = run_sum / run_cnt if run_cnt else ay[i]
    resid = [ay[i] - ref[i] for i in range(len(at))]
    sig_r = mad_sigma(resid)
    gthr = max(0.5, 5.0 * sig_r)
    for i in range(len(at)):
        if abs(resid[i]) <= gthr:
            continue
        ok = True
        for nb in (i - 1, i + 1):
            if 0 <= nb < len(at) and abs(resid[nb]) >= 0.6 * gthr:
                ok = False
                break
        if ok:
            clean[i] = False

    # ---- 1-day bins (median of cleaned log values; raw median kept
    # for rule C) ----
    t_start = math.floor(at[0])
    nb = int(math.floor(at[-1])) - t_start + 1
    bin_clean = [[] for _ in range(nb)]
    bin_raw = [[] for _ in range(nb)]
    for idx in range(len(at)):
        b = int(math.floor(at[idx])) - t_start
        if 0 <= b < nb:
            bin_raw[b].append(ay[idx])
            if clean[idx]:
                bin_clean[b].append(ay[idx])
    bt, bv, braw = [], [], []
    for b in range(nb):
        if not bin_clean[b]:
            continue
        bt.append(t_start + b + 0.5)
        bv.append(med(bin_clean[b]))
        braw.append(med(bin_raw[b]))
    if len(bt) < 6:
        return "no_change", None
    B = len(bt)

    # ---- gap-aware smoothing ----
    def smooth(vals, half):
        out = [0.0] * len(vals)
        for j in range(len(vals)):
            a = bisect_left(bt, bt[j] - half, 0, j + 1)
            b = bisect_right(bt, bt[j] + half, j)
            out[j] = mean(vals[a:b])
        return out

    sm7 = smooth(bv, 3.5)
    sm3 = smooth(bv, 1.5)
    sigma = max(mad_sigma([bv[j] - sm7[j] for j in range(B)]), 0.02)

    # ---- candidate scan: every bin as a possible onset; pre window
    # walks back up to 30 days for >= 6 bins spanning >= 10 days
    # (so a step across a sampling gap still finds its pre level);
    # post level from a short (14d) and a long (60d) window, the
    # short catching spikes, the long catching slow rises. ----
    P = [0.0]
    for x in sm7:
        P.append(P[-1] + x)
    dmin = 0.08
    best = None
    for k in range(B):
        tk = bt[k]
        i0 = bisect_left(bt, tk - 30.0, 0, k)
        if k - i0 < 6:
            continue
        if bt[k - 1] - bt[i0] < 10.0:
            continue
        pre_mean = (P[k] - P[i0]) / (k - i0)
        j1 = bisect_right(bt, tk + 14.0, k)
        if j1 - k < 4:
            j1 = bisect_right(bt, tk + 21.0, k)
        j2 = bisect_right(bt, tk + 60.0, k)
        # The short window catches spikes; the long window catches
        # slow rises and steps across a sampling gap.  If the short
        # window is empty (a gap right after the candidate), the long
        # window still gets its chance instead of skipping the
        # candidate outright.  The long window needs only >= 2 bins:
        # after a long gap the first post-gap bins are the only
        # evidence, and a 2-bin mean is still a real departure when
        # z clears 4.
        windows = []
        if j1 - k >= 4:
            windows.append(j1)
        if j2 - k >= 2:
            windows.append(j2)
        if not windows:
            continue
        for jx in windows:
            if jx <= k:
                continue
            post_mean = (P[jx] - P[k]) / (jx - k)
            d = post_mean - pre_mean
            if d < dmin:
                continue
            se = sigma * math.sqrt(1.0 / (k - i0) + 1.0 / (jx - k))
            z = d / se if se > 0 else 0.0
            if z < 4.0:
                continue
            if best is None or z > best[0] + 1e-12 or (
                    abs(z - best[0]) <= 1e-12 and d > best[1]):
                best = (z, d, k)
    if best is None:
        return rule_c_or_no_change(bt, braw, at, clean, sigma)

    _, _, k = best
    tk = bt[k]
    i0 = bisect_left(bt, tk - 30.0, 0, k)
    pre_level = med(sm7[i0:k])
    # Robust baseline for the rise onset: the 25th percentile of the
    # pre window (the median is inflated when the window already
    # contains risen values), plus the pre-window drift rate for the
    # slope gate in threshold_onset.
    pre_sorted = sorted(sm7[i0:k])
    pre_q25 = pre_sorted[max(0, len(pre_sorted) // 4 - 1)] if pre_sorted else pre_level
    n_pre = k - i0
    if n_pre >= 3:
        mx = sum(bt[i0:k]) / n_pre
        my = sum(sm7[i0:k]) / n_pre
        num = sum((bt[j] - mx) * (sm7[j] - my) for j in range(i0, k))
        den = sum((bt[j] - mx) ** 2 for j in range(i0, k))
        slope_pre = num / den if den > 0 else 0.0
    else:
        slope_pre = 0.0
    # Preliminary onset for the confirmation gate: the kink fit
    # (independent of the candidate's pre window).  The candidate
    # tk drifts late for a gradual rise, so measuring the post span
    # from tk would reject a genuine late rise whose true onset
    # still leaves >= 14 days of post-onset readings.
    kink_tau = kink_onset(bt, sm7, tk)
    gate_onset = kink_tau if kink_tau is not None else tk
    post_times = [at[i] for i in range(len(at))
                  if clean[i] and at[i] >= gate_onset]
    pre_times = [at[i] for i in range(len(at))
                 if clean[i] and gate_onset - 30.0 <= at[i] < gate_onset]
    # Confirmed-change gate: enough readings on both sides.
    if (len(post_times) < 7 or (post_times[-1] - post_times[0]) < 14.0
            or len(pre_times) < 6 or (pre_times[-1] - pre_times[0]) < 10.0):
        return rule_c_or_no_change(bt, braw, at, clean, sigma)

    peak_level = max(sm3[j] for j in range(k, B))
    j_end0 = bisect_left(bt, bt[-1] - 14.0)
    end_level = med(sm7[j_end0:])
    # Early vs late post levels by BIN COUNT quartiles (not time):
    # a sampling gap right after onset would leave the first time
    # quarter empty and falsely read as "still at the pre level".
    post_bins = list(range(k, B))
    n_post = len(post_bins)
    q1 = max(1, n_post // 4)
    early_level = med([sm7[j] for j in post_bins[:q1]])
    late_level = med([sm7[j] for j in post_bins[-q1:]])
    j_st1 = bisect_right(bt, bt[0] + 14.0)
    start_level = med(sm7[:max(j_st1, 1)])
    tol = max(0.15, 1.5 * sigma)

    # Return to an earlier high regime is not a new change.
    if start_level - pre_level > tol and abs(end_level - start_level) < tol:
        return "no_change", None

    # Spike: elevation well above pre, end level mostly recovered.
    if (peak_level - pre_level >= max(0.15, 2.0 * sigma)
            and (end_level - pre_level) < 0.45 * (peak_level - pre_level)):
        elev = [i for i in range(len(at))
                if clean[i] and at[i] >= tk
                and ay[i] > pre_level + 0.45 * (peak_level - pre_level)]
        if len(elev) < 3 or (elev and at[elev[-1]] - at[elev[0]] < 2.0):
            return "no_change", None  # brief transient, not a spike
        label = "spike_recovery"
        onset = first_exceedance(bt, sm3, max(0, k - 5), pre_level, sigma)
    elif (late_level - early_level > tol
            and late_level - early_level > 0.25 * (end_level - pre_level)):
        # A rise keeps climbing through the end: the late-minus-early
        # climb must be a real fraction of the total departure, so a
        # step whose plateau merely wobbles (or a short ramp) is not
        # mistaken for a rise.
        label = "sustained_rise"
        onset = kink_tau
        if onset is None:
            onset = threshold_onset(bt, sm7, i0, pre_q25, sigma, slope_pre)
    else:
        label = "step_stable"
        onset = refine_onset_step(bt, sm3, tk)
    onset = min(max(onset, t[0]), t[-1])
    if not math.isfinite(onset):
        return "insufficient_data", None
    return label, round(onset, 4)


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.loads(fh.read().strip())
    label, onset = classify(data["timestamps"], data["values"])
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"label": label, "onset_time": onset},
                            separators=(",", ":"), allow_nan=False) + "\n")
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        stem = fn[:-3]
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            label, onset = process_file(os.path.join(in_dir, fn), out_path)
        except Exception:
            label, onset = "insufficient_data", None
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"label": label, "onset_time": onset},
                                    separators=(",", ":"),
                                    allow_nan=False) + "\n")
        sys.stderr.write("%s: %s %s\n" % (stem, label, onset))


if __name__ == "__main__":
    main()
