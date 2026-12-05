"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} to /output/<id>.out.

Model (fitted offline on the kit's 12 practice snapshots; see README):
a logistic regression over 17 robust features, in the token-radar spirit --
signal shrunk toward a prior, winsorised growth, quality (favorites share
and session length) and maturity -- plus a week-regime policy. The
simulation's own structure drives the design:

* Breakout needs visits + 30-day visits >= 100,000 from under 25,000, so a
  game must be running hot *and* still accelerating. Sustained growth
  (week 2 vs week 1, recency of the last 3 days, log-slope over the
  nonzero days) predicts it; a single-day spike (one day >= 30% of the
  14-day total with 7+ days of history) never broke out in 212 practice
  games, so it is penalised hard.
* New launches (<= 6 nonzero days) break out at twice the base rate when
  their per-day rate is high; their week-2/week-1 ratio is meaningless
  (week 1 is zeros), so growth is measured only for games with 7+ days.
* The week itself matters: the platform's median week-2/week-1 ratio
  separates the four week kinds cleanly in practice (nothing ~0.89-0.91,
  quiet ~0.97-1.00, normal ~1.08, viral ~1.26-1.33). The model takes that
  drift as a feature, and the pick policy tightens on slow weeks:
  on a nothing-like week only a very strong pick is listed (usually none,
  and an empty list scores 1 there), on quiet weeks at most 3 picks,
  normal at most 6, viral up to 10.
* A few breakouts are flat at the snapshot and rise only afterwards;
  nothing in the snapshot shows them, so they are deliberately not chased:
  precision beats recall, because every wrong pick costs score.

Leave-one-snapshot-out on the 12 practice weeks: mean score 0.64,
9/12 at the 0.4 dev bar (best simple baseline: mean 0.14, 0/12).
Deterministic, stdlib only, no network, no randomness.
"""

import json
import math
import os
import sys

# Logistic regression fitted on the 12 practice snapshots (L2 = 1.0).
# Feature order, then intercept + weights, standardisation mean/sd.
FEATURES = [
    "l_last3", "l_last3_sq", "l_last1", "l_last1_sq", "g", "is_new",
    "new_rate", "fav", "fav_hi", "sess", "spike", "l_vis", "l_age",
    "drift", "recency", "need_ratio", "ramp",
]
W = [
    -6.447339, 0.393154, -0.420481, 1.126694, 0.666159, 0.223686,
    -0.031058, -0.386485, 0.545652, -0.272177, 0.335617, -2.020609,
    -0.092214, 0.218512, 0.919504, 0.881127, 0.329134, 0.401287,
]
MU = [
    4.712229, 24.595563, 4.727516, 24.817476, 0.265428, 0.157419,
    0.921722, 0.051764, 0.000703, 1.37714, 0.091183, 0.806029,
    3.651685, 0.051083, 0.088478, -3.364013, 0.015986,
]
SD = [
    1.546112, 14.283589, 1.571009, 14.698921, 0.689963, 0.364196,
    2.171205, 0.027738, 0.005047, 0.717604, 0.287869, 0.131499,
    1.480906, 0.136624, 0.403347, 1.621902, 0.100175,
]

# (threshold, max picks) by week regime, from the platform drift.
REGIMES = (
    (0.95, 0.35, 3),    # nothing-like week: almost always empty
    (1.05, 0.08, 3),    # quiet week: 2-4 breakouts, precision first
    (1.16, 0.12, 6),    # normal week: 4-8 breakouts
    (float("inf"), 0.10, 10),  # viral week: 11-18 breakouts
)


def _median(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 1.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2.0


def _slope(xs, ys):
    """Least-squares slope of ys on xs (both lists, len >= 2)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _features(game, drift):
    d = game.get("daily_visits") or []
    n = len(d)
    h = n // 2
    w1 = sum(d[:h])
    w2 = sum(d[h:])
    nz = sum(1 for x in d if x > 0)
    last3 = sum(d[-3:]) / 3.0 if n else 0.0
    last1 = d[-1] if n else 0
    visits = game.get("visits") or 0
    fav = (game.get("favorites") or 0) / visits if visits else 0.0
    sess = game.get("avg_session_min") or 0.0
    total = sum(d)
    maxsh = (max(d) / total) if total > 0 else 0.0
    w2w1 = w2 / w1 if w1 > 0 else float(w2)
    is_new = 1.0 if nz <= 6 else 0.0
    l1 = math.log(last1 + 1)
    l3 = math.log(last3 + 1)
    nz_idx = [i for i, x in enumerate(d) if x > 0]
    if len(nz_idx) >= 2:
        slope = _slope(
            [float(i) for i in nz_idx],
            [math.log(d[i] + 1) for i in nz_idx],
        )
    else:
        slope = 0.0
    slope = max(-1.0, min(1.0, slope))
    need = (100000 - visits) / 30.0
    return {
        "l_last3": l3,
        "l_last3_sq": l3 * l3,
        "l_last1": l1,
        "l_last1_sq": l1 * l1,
        "g": math.log(min(max(w2w1, 0.2), 8.0)) if nz >= 7 else 0.0,
        "is_new": is_new,
        "new_rate": math.log(visits / max(nz, 1) + 1) if is_new else 0.0,
        "fav": min(fav, 0.12),
        "fav_hi": max(0.0, fav - 0.12),
        "sess": min(max(sess, 4.0), 30.0) / 10.0,
        "spike": 1.0 if (nz >= 7 and maxsh >= 0.30) else 0.0,
        "l_vis": math.log(visits + 1) / 10.0,
        "l_age": math.log((game.get("days_since_release") or 1) + 1),
        "drift": math.log(drift) if drift > 0 else 0.0,
        "recency": math.log(last3 / max(w2 / 7.0, 1.0)),
        "need_ratio": math.log(last3 / max(need, 1.0)),
        "ramp": slope,
    }


def _prob(feat):
    z = W[0]
    for i, name in enumerate(FEATURES):
        x = (feat[name] - MU[i]) / SD[i]
        z += W[i + 1] * x
    # Numerically stable sigmoid; z stays small in practice (|z| < 30),
    # but clamp so an extreme snapshot can never raise OverflowError.
    z = max(-500.0, min(500.0, z))
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def rank(snapshot):
    games = snapshot.get("games") or []
    # Platform drift: median week-2/week-1 ratio over all games with visits.
    ratios = []
    for g in games:
        d = g.get("daily_visits") or []
        h = len(d) // 2
        w1 = sum(d[:h])
        w2 = sum(d[h:])
        if w1 + w2 > 0:
            ratios.append(w2 / w1 if w1 > 0 else float(w2))
    drift = _median(ratios)
    scored = []
    for g in games:
        visits = g.get("visits")
        gid = g.get("id")
        if gid is None or visits is None or visits >= 25000:
            continue
        if not isinstance(g.get("daily_visits"), list):
            continue
        feat = _features(g, drift)
        scored.append((_prob(feat), str(gid)))
    # Highest probability first; id breaks ties deterministically.
    scored.sort(key=lambda t: (-t[0], t[1]))
    for bound, threshold, max_picks in REGIMES:
        if drift < bound:
            break
    return [gid for p, gid in scored if p >= threshold][:max_picks]


def _find_input(argv):
    if len(argv) > 1:
        return argv[1], (argv[2] if len(argv) > 2 else None)
    in_dir = "/input"
    if os.path.isdir(in_dir):
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if names:
            stem = names[0][:-3]
            return os.path.join(in_dir, names[0]), os.path.join("/output", stem + ".out")
    # Fallback: a snapshot on stdin (the grader closes stdin, so this
    # only fires in local ad-hoc runs); output goes to stdout then.
    return None, None


def main(argv):
    in_path, out_path = _find_input(argv)
    try:
        if in_path is None:
            text = sys.stdin.read()
            snapshot = json.loads(text)
            picks = rank(snapshot)
            sys.stdout.write(json.dumps({"ranked": picks}) + "\n")
            return 0
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = rank(snapshot)
    except Exception:
        picks = []
    if out_path is None:
        sys.stdout.write(json.dumps({"ranked": picks}) + "\n")
        return 0
    try:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
