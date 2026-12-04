"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits
in the next 30 days.

Model: logistic regression fitted on the 12 public practice snapshots
(2,325 eligible games, 68 breakouts), validated leave-one-out. Features are
built from each game's 14 daily visit counts, its favorites share and session
length, plus a platform-drift read of the whole snapshot (which tells quiet,
normal, viral and no-breakout weeks apart).

Two design points that matter:
- Robust levels. A one-day spike inflates the last-3-day mean, so the model
  also sees the median of the last 5 nonzero days (L) and the ratio of the
  last-3 mean to L ("jump"). Spike traps collapse to their flat baseline
  under the robust features; steady growers keep their level and growth.
- A confidence gate. No-breakout weeks score 1 only for an empty list, so
  when the platform drift is below 0.08 the answer is empty, and otherwise
  the list is capped by drift band (quiet 5, normal 8, viral 10) and by a
  per-game probability floor of 0.08. Extra picks dilute the score, so the
  list is never padded to 10.

Usage:
    python3 main.py                # reads every /input/*.in, writes /output/*.out
    python3 main.py in.json out.json   # single snapshot (input path, output path)

Python 3.13, standard library only. Deterministic: no randomness, ties are
broken by game id, output is one compact JSON line.
"""

import glob
import json
import math
import os
import sys
from statistics import median

# Fitted on all 12 practice snapshots (logistic regression, l2 = 0.01).
# Features, in order:
#   slope, log_grow, log_level, log_ratio, log_spike, afterspike, fav, sess,
#   young, log_age, drift, grow_rob, jump, log_level_r, log_ratio_r,
#   young_x_level, young_x_quality
MU = [0.0165, 0.0839, 4.7122, -3.1976, 0.6654, 0.6773, 0.0525, 0.3475,
      0.1273, 3.5728, 0.3523, 0.0965, 0.1098, 4.6847, -3.2232, 0.7397, 0.0756]
SD = [0.1317, 0.537, 1.5461, 1.3539, 0.861, 0.2695, 0.0298, 0.1937,
      0.3333, 1.5817, 0.3413, 0.5039, 0.3488, 1.5141, 1.3115, 1.9715, 0.2269]
W = [0.1331, 0.0715, 0.1587, 0.1741, -0.0046, 0.4424, 0.2234, 0.1374,
     -0.0383, -0.0876, 0.3633, 0.2059, -0.1545, 0.2094, 0.2343, -0.0153, 0.0671]
B = -3.871

GATE = 0.08        # minimum breakout probability for a pick
DRIFT_NONE = 0.08  # below this drift, the week is treated as no-breakout
DRIFT_QUIET = 0.28 # drift band boundaries for the list-length cap
DRIFT_NORMAL = 0.48
MAXLEN_QUIET = 5
MAXLEN_NORMAL = 8
MAXLEN_VIRAL = 10


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def platform_drift(games):
    """Aggregate daily visits across the snapshot: mean of the last 3 days
    vs mean of the first 3, as a fraction of the first 3. Viral weeks drift
    up strongly, quiet weeks modestly, no-breakout weeks barely at all."""
    if not games:
        return 0.0
    nd = len(games[0]["daily_visits"])
    if nd < 3:
        return 0.0
    first = sum(sum(g["daily_visits"][i] for g in games) for i in range(3)) / 3.0
    if first <= 0:
        return 0.0
    last = sum(sum(g["daily_visits"][i] for g in games) for i in range(nd - 3, nd)) / 3.0
    return (last - first) / first


def features(g, drift):
    dv = g["daily_visits"]
    n = len(dv)

    # Trailing nonzero run (a young launch has only a few nonzero days).
    nz = 0
    for v in reversed(dv):
        if v > 0:
            nz += 1
        else:
            break

    last3 = sum(dv[-3:]) / 3.0
    prev3 = sum(dv[-6:-3]) / 3.0 if n >= 6 else last3
    base_days = dv[:-3] if n > 3 else dv[:]
    base = median(base_days) if base_days else 0
    mx = max(dv) if dv else 0
    req = (100000 - g["visits"]) / 30.0  # daily visits still needed, on average

    # Robust level: median of the last 5 nonzero days. For a young game with
    # fewer than 3 nonzero days, the mean of what exists. A one-day spike
    # cannot move this; a steady grower's level survives it.
    nzvals = [v for v in dv[-7:] if v > 0]
    if len(nzvals) >= 3:
        level_r = median(nzvals[-5:])
    elif nzvals:
        level_r = sum(nzvals) / len(nzvals)
    else:
        level_r = 0.0
    prev_vals = [v for v in dv[-12:-5] if v > 0]
    if len(prev_vals) >= 3:
        level_prev = median(prev_vals[-5:])
    elif prev_vals:
        level_prev = sum(prev_vals) / len(prev_vals)
    else:
        level_prev = level_r

    # Log-linear slope of the last 7 nonzero daily counts.
    pts = [(i, math.log(v)) for i, v in enumerate(dv[-7:]) if v > 0]
    if len(pts) >= 3:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        den = sum((x - mean_x) ** 2 for x in xs)
        slope = (sum((x - mean_x) * (y - mean_y) for x, y in pts) / den
                 if den > 0 else 0.0)
    else:
        slope = 0.0

    fav = g["favorites"] / g["visits"] if g["visits"] > 0 else 0.0
    sess = g["avg_session_min"]
    young = 1.0 if nz <= 4 else 0.0
    log_level = math.log(last3 + 1.0)
    log_level_r = math.log(level_r + 1.0)
    grow_rob = (clip(math.log(level_r / level_prev), -1.0, 2.0)
                if level_r > 0 and level_prev > 0 else 0.0)
    jump = (clip(math.log(last3 / level_r), 0.0, 3.0)
            if level_r > 0 and last3 > 0 else 0.0)

    return [
        clip(slope, -0.3, 0.5),
        clip(math.log(last3 / prev3), -1.0, 2.0) if prev3 > 0 and last3 > 0 else 0.0,
        log_level,
        clip(math.log(last3 / req), -5.0, 1.0) if req > 0 and last3 > 0 else -5.0,
        clip(math.log(mx / base), 0.0, 4.0) if base > 0 and mx > 0 else 0.0,
        (dv[-1] / mx) if mx > 0 else 0.0,
        fav,
        sess / 40.0,
        young,
        math.log(max(1, g["days_since_release"])),
        drift,
        grow_rob,
        jump,
        log_level_r,
        clip(math.log(level_r / req), -5.0, 1.0) if req > 0 and level_r > 0 else -5.0,
        young * log_level_r,
        young * (fav * 5.0 + sess / 40.0),
    ]


def breakout_prob(feats):
    z = B
    for w, x, mu, sd in zip(W, feats, MU, SD):
        z += w * (x - mu) / sd
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snapshot):
    games = snapshot.get("games", [])
    drift = platform_drift(games)
    if drift < DRIFT_NONE:
        return []
    if drift < DRIFT_QUIET:
        maxlen = MAXLEN_QUIET
    elif drift < DRIFT_NORMAL:
        maxlen = MAXLEN_NORMAL
    else:
        maxlen = MAXLEN_VIRAL
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue  # not eligible
        p = breakout_prob(features(g, drift))
        if p >= GATE:
            scored.append((-p, g["id"]))
    scored.sort()
    return [gid for _, gid in scored[:maxlen]]


def run_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        snapshot = json.load(f)
    ranked = rank_snapshot(snapshot)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


def main(argv):
    if len(argv) >= 3:
        run_file(argv[1], argv[2])
    elif len(argv) == 2:
        src = argv[1]
        stem = os.path.splitext(os.path.basename(src))[0]
        run_file(src, os.path.join(os.path.dirname(src), stem + ".out"))
    else:
        # The grader mounts the case at /input and /output in its sandbox;
        # on the process driver those mounts arrive as environment
        # variables (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR) naming the
        # host directories instead. Read the variables when set, fall back
        # to the sandbox paths.
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        in_files = sorted(glob.glob(os.path.join(in_dir, "*.in")))
        for src in in_files:
            stem = os.path.splitext(os.path.basename(src))[0]
            run_file(src, os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main(sys.argv)
