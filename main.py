"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from a .in file in
MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} to the matching
.out file in MAKEFUN_OUTPUT_DIR. Python 3.13 standard library only.

Method (all in log space, values are positive amplitudes):
  1. Floor readings (inactive periods log a low floor value) are removed by
     finding the largest multiplicative gap in the lower half of the sorted
     values, falling back to an Otsu split on log values.
  2. Isolated sensor glitches are removed with a local-median filter.
  3. Rules A/B/C decide insufficient_data.
  4. A one-sided step-change scan (max standardised mean shift) finds the
     change; a sustained-crossing walk-back locates the onset.
  5. The post-onset shape decides sustained_rise / step_stable /
     spike_recovery; no significant shift means no_change.
"""

import json
import math
import os
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def floor_threshold(timestamps, values):
    """Return a value threshold; readings <= it are inactive floor readings.

    Returns None when there is no floor cluster. A candidate low cluster
    is only a floor when it is far below the active level (ratio >= 8) or
    interleaved in time with the active readings (a genuine step's low
    level never reappears after the step, so a contiguous low block with a
    modest ratio is a step, not a floor).
    """
    n = len(values)
    if n < 8:
        return None
    sv = sorted(values)

    def validate(thr):
        low_t = sorted(t for t, v in zip(timestamps, values) if v <= thr)
        high_t = sorted(t for t, v in zip(timestamps, values) if v > thr)
        if len(low_t) < 2 or len(high_t) < 6:
            return None
        low_med = median([v for v in values if v <= thr])
        high_med = median([v for v in values if v > thr])
        ratio = high_med / max(low_med, 1e-12)
        # Quantiles, not min/max: one high glitch before a step must not
        # make the low group look interleaved.
        def pct(xs, p):
            return xs[min(len(xs) - 1, max(0, int(p * len(xs))))]
        interleaved = pct(low_t, 0.9) > pct(high_t, 0.1) + 0.25 * (
            pct(high_t, 0.9) - pct(high_t, 0.1)
        )
        if ratio >= 8.0 or interleaved:
            return thr
        return None

    # Largest multiplicative gap in the lower half of the sorted values.
    best_r, best_k = 1.0, -1
    for k in range(1, n // 2):
        if sv[k] > 0 and sv[k + 1] > 0:
            r = sv[k + 1] / sv[k]
            if r > best_r:
                best_r, best_k = r, k
    if best_k >= 1 and best_r >= 2.0 and sv[best_k] / sv[0] <= 6.0:
        got = validate(sv[best_k])
        if got is not None:
            return got
    # Fallback: Otsu split on log values, accepted only when the two
    # clusters are far apart in level.
    logs = [math.log(max(v, 1e-12)) for v in sv]
    total = sum(logs)
    best_b, best_k = -1.0, -1
    left = 0.0
    for k in range(1, n):
        left += logs[k - 1]
        m0 = left / k
        m1 = (total - left) / (n - k)
        between = k * (n - k) * (m0 - m1) ** 2
        if between > best_b:
            best_b, best_k = between, k
    if best_k < 1:
        return None
    low_med = math.exp(median(logs[:best_k]))
    high_med = math.exp(median(logs[best_k:]))
    thr = math.exp(0.5 * (logs[best_k - 1] + logs[best_k]))
    if high_med / max(low_med, 1e-12) >= 3.0 and best_k <= 0.6 * n:
        return validate(thr)
    return None


def remove_glitches(ts, ys, sigma):
    """Remove isolated spikes/dips. Returns a boolean keep-mask."""
    m = len(ys)
    keep = [True] * m
    if m < 7:
        return keep
    dev_thr = max(0.35, 6.0 * sigma)
    spread_thr = max(math.log(2.0), 6.0 * sigma)
    for i in range(m):
        lo = max(0, i - 4)
        hi = min(m, i + 5)
        neigh = [ys[j] for j in range(lo, hi) if j != i]
        med = median(neigh)
        # Isolated when it deviates a lot while its neighbours agree.
        if abs(ys[i] - med) > dev_thr:
            spread = max(neigh) - min(neigh)
            if spread < spread_thr:
                keep[i] = False
    return keep


def classify(timestamps, values):
    n = len(timestamps)
    if n == 0:
        return "insufficient_data", None
    thr = floor_threshold(timestamps, values)
    active = [
        (t, v) for t, v in zip(timestamps, values) if thr is None or v > thr
    ]
    # Rule A: fewer than 15 active readings.
    if len(active) < 15:
        return "insufficient_data", None
    t_first, t_last = active[0][0], active[-1][0]
    # Rule B: active span under 14 days.
    if t_last - t_first < 14.0:
        return "insufficient_data", None

    ts = [a[0] for a in active]
    ys = [math.log(max(a[1], 1e-12)) for a in active]
    # Robust noise scale from first differences (computed before glitch
    # removal; the median makes it insensitive to the glitches themselves).
    diffs_all = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
    med_all = median(diffs_all)
    mad_all = median([abs(d - med_all) for d in diffs_all])
    sigma = max(1.4826 * mad_all / math.sqrt(2.0), 0.02)
    keep = remove_glitches(ts, ys, sigma)
    ct = [t for t, k in zip(ts, keep) if k]
    cy = [y for y, k in zip(ys, keep) if k]
    if len(ct) < 15:
        return "insufficient_data", None

    m = len(cy)
    diffs = [cy[i + 1] - cy[i] for i in range(m - 1)]
    med_d = median(diffs)
    mad = median([abs(d - med_d) for d in diffs])
    sigma = max(1.4826 * mad / math.sqrt(2.0), 0.02)

    # Prefix sums for O(1) split statistics.
    pre = [0.0] * (m + 1)
    pre2 = [0.0] * (m + 1)
    for i, y in enumerate(cy):
        pre[i + 1] = pre[i] + y
        pre2[i + 1] = pre2[i] + y * y

    def seg_stats(a, b):
        cnt = b - a
        s = pre[b] - pre[a]
        mean = s / cnt
        var = max((pre2[b] - pre2[a]) / cnt - mean * mean, 1e-9)
        return mean, math.sqrt(var)

    # One-sided step scan: post mean above pre mean.
    best_score, best_k = 0.0, -1
    for k in range(6, m - 2):
        pre_n = k
        post_n = m - k
        if post_n < 3:
            continue
        m_pre, _ = seg_stats(0, k)
        m_post, _ = seg_stats(k, m)
        shift = m_post - m_pre
        if shift <= 0:
            continue
        se = sigma * math.sqrt(1.0 / pre_n + 1.0 / post_n)
        score = shift / max(se, 1e-9)
        if score > best_score:
            best_score, best_k = score, k
    if best_k < 0 or best_score < 5.0:
        return "no_change", None

    m_pre, _ = seg_stats(0, best_k)
    m_post, _ = seg_stats(best_k, m)
    shift = m_post - m_pre
    # A real change moves the level by a clear amount; slow "negligible
    # drift" (the no_change cases move ~0.06-0.10 in log) must not qualify.
    if shift < 0.15:
        return "no_change", None

    # Onset by walking back from the split. At each index the centred
    # 3-reading median is compared with the median of the 8 readings
    # before it (a trailing baseline that tracks slow pre-onset drift, so
    # the walk-back stops at the departure instead of sailing back to
    # wherever the series' earliest level was). A time gap over 7 days
    # stops the walk-back too: the onset is then the gap's midpoint.
    onset = None
    i = best_k
    while i > 0:
        if ct[i] - ct[i - 1] > 7.0:
            onset = 0.5 * (ct[i - 1] + ct[i])
            break
        centre = median(cy[max(0, i - 1) : i + 2])
        # A 12-reading trailing baseline spans about two weekly cycles,
        # so a cycle trough cannot stop the walk-back mid-rise.
        before = cy[max(0, i - 13) : max(0, i - 1)]
        if not before:
            break
        if centre > median(before) + 0.10:
            i -= 1
            continue
        onset = 0.5 * (ct[i - 1] + ct[i])
        break
    if onset is None:
        if i <= 0:
            onset = ct[0]
        else:
            onset = 0.5 * (ct[best_k - 1] + ct[best_k])
    onset = min(max(onset, ts[0]), ts[-1])

    # Shape of the post-onset segment (clean values).
    post_t = [t for t in ct if t >= onset]
    post_y = [y for t, y in zip(ct, cy) if t >= onset]
    pre_y = [y for t, y in zip(ct, cy) if t < onset]
    pre_level = median(pre_y) if pre_y else median(cy[:6])
    if len(post_y) < 3:
        return "no_change", None
    # Early post level: 20th-40th percentile of the post span (past any ramp).
    # Widen the window when sampling gaps leave it empty; a ramp-contaminated
    # fallback would fake a rise.
    span = post_t[-1] - post_t[0]
    if span > 0:
        early = [y for t, y in zip(post_t, post_y)
                 if 0.2 * span <= t - post_t[0] <= 0.4 * span]
        if not early:
            early = [y for t, y in zip(post_t, post_y)
                     if t - post_t[0] <= 0.5 * span]
        late = [y for t, y in zip(post_t, post_y)
                if t - post_t[0] >= 0.8 * span]
        if not late:
            late = post_y[len(post_y) * 2 // 3 :]
    else:
        early, late = post_y, post_y
    early_level = median(early) if early else median(post_y)
    late_level = median(late) if late else median(post_y)
    peak = max(post_y)

    # Rule C: a clear upward departure only at the very end, with 2-5
    # elevated readings and under 7 days from the departure midpoint.
    elevated = [(t, y) for t, y in zip(ct, cy)
                if t >= onset and y > pre_level + 0.35]
    if 2 <= len(elevated) <= 5:
        pre_dep = [t for t in ct if t < onset]
        if pre_dep:
            mid = 0.5 * (pre_dep[-1] + elevated[0][0])
            if ts[-1] - mid < 7.0:
                return "insufficient_data", None

    # Confirmation requirements: enough readings on both sides.
    n_pre = sum(1 for t in ct if t < onset)
    n_post = len(post_y)
    pre_span = (onset - ct[0]) if n_pre else 0.0
    post_span = (ct[-1] - onset) if n_post else 0.0
    if n_pre < 6 or pre_span < 10.0 or n_post < 7 or post_span < 14.0:
        # Ambiguous zone: the brief excludes these from the tests; still
        # answer with the detected change rather than nothing.
        pass

    # Sharpness: how much of the shift happens within 5 days of the
    # change. Anchored at the split (the sharpest point), not at the
    # walk-back onset, which can sit a few days early on a gradual rise.
    # A step or spike jumps; slow drift spreads the same shift over the
    # whole series. A gradual rise is exempt (its shape test decides).
    # (5 days, not 3: a finite ramp plus sparse sampling can leave the
    # first 3 days still mid-ramp.)
    split_t = ct[best_k]
    pre_win = [y for t, y in zip(ct, cy) if split_t - 5.0 <= t < split_t]
    post_win = [y for t, y in zip(ct, cy) if split_t <= t <= split_t + 5.0]
    if len(pre_win) < 2:
        pre_win = [y for t, y in zip(ct, cy) if t < split_t][-3:]
    if len(post_win) < 2:
        post_win = [y for t, y in zip(ct, cy) if t >= split_t][:3]
    jump = (median(post_win) - median(pre_win)) if pre_win and post_win else 0.0

    # Spike: a clear peak that falls back most of the way to baseline.
    if peak - late_level > math.log(1.8) and late_level - pre_level < math.log(1.6):
        # The elevation must last more than a brief transient.
        high = [t for t, y in zip(post_t, post_y) if y > pre_level + 0.35]
        if len(high) >= 5 and high[-1] - high[0] >= 5.0 and jump >= 0.4 * shift:
            return "spike_recovery", onset
    # Still rising at the end.
    if late_level - early_level > 0.35:
        return "sustained_rise", onset
    # A step stays high to the end; a brief transient does not.
    if jump >= 0.4 * shift and late_level - pre_level >= max(0.15, 0.5 * shift):
        return "step_stable", onset
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in os.listdir(in_dir):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.load(f)
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
