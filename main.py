#!/usr/bin/env python3.13
"""Undervisited Radar v1 — Rank the Next Roblox Breakout.

Reads a snapshot from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out. Stdlib only, no network, fully deterministic
(no randomness, no clock, no dict-order dependence).

Approach (measured on the kit's 13 dev examples: 92/100, E0 baseline 4/100):
  - Eligibility first: only games with visits < 25,000.
  - Per game, from the snapshot only (no future data):
      * robust growth: Theil-Sen slope of log1p(daily visits) over the
        ACTIVE window (since the first non-zero day). A slope over the
        full 14 days is fooled by zero padding: a declining launch looks
        like +0.20/day growth because most day pairs span the zeros.
      * level: log1p(mean of the last 3 days).
      * momentum: log-growth of the last 3 days vs the previous 3.
      * session: avg_session_min.
    Each feature is rank-normalised within the snapshot and combined
    with weights slope 0.40 / level 0.30 / momentum 0.15 / session 0.08
    (favorites share was ablated out: it changed nothing on dev).
  - A model check per game: exponential extrapolation of the active
    slope (capped at +0.10/day, flat when the active window is short)
    predicts the 30-day cumulative total; model = log(pred/100000).
  - Dead-week gate: when the snapshot is large (>= 20 eligible games)
    AND fewer than 3 games pass model >= 0 with momentum >= 0.1 AND the
    best model is below 0.65, the week has no plausible breakout and
    the answer is the empty list (the only passing answer on a
    no-breakout week). On dev this fires exactly on p10-p12 and on no
    breakout week.
  - Adaptive list length: keep picks whose score is within 0.10 of the
    top score, at least 3 picks when the gate passes, at most 10.
    Short lists matter: with only 2 true breakouts, a 10-pick list
    dilutes the DCG denominator below the bar.

Usage: python3 main.py            (reads /input/*.in, writes /output/*.out)
       python3 main.py in out     (single case, for local testing)
"""

import json
import math
import os
import sys

VISITS_CAP = 25000
BREAKOUT_TARGET = 100000
MAX_PICKS = 10
GATE_MIN_ELIGIBLE = 20
GATE_MIN_STRONG = 3
GATE_MAX_MODEL = 0.65
TOP_DELTA = 0.10
MIN_PICKS = 3
W_SLOPE = 0.40
W_LEVEL = 0.30
W_MOMENTUM = 0.15
W_SESSION = 0.08


def _num(value, default=0.0):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if out != out or out in (float("inf"), float("-inf")):
        return default
    return out


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def _winsorize(daily, k=3.0):
    m = _median(daily)
    if m <= 0:
        return list(daily)
    cap = k * m
    return [x if x < cap else cap for x in daily]


def _theil_sen(y):
    n = len(y)
    if n < 4:
        return 0.0
    slopes = []
    for i in range(n):
        yi = y[i]
        for j in range(i + 1, n):
            slopes.append((y[j] - yi) / (j - i))
    return _median(slopes)


def _features(game):
    """All features for one game, snapshot data only."""
    raw_daily = game.get("daily_visits") or []
    if not isinstance(raw_daily, list):
        raw_daily = []
    daily = [_num(x) for x in raw_daily]
    visits = _num(game.get("visits"), 0.0)
    sess = _num(game.get("avg_session_min"), 0.0)

    first_nz = len(daily)
    for i, x in enumerate(daily):
        if x > 0:
            first_nz = i
            break
    active = daily[first_nz:] if first_nz < len(daily) else []
    aw = _winsorize(active)
    lw = [math.log1p(x) for x in aw]
    slope = _theil_sen(lw)
    slope = max(-0.10, min(0.20, slope))

    w = _winsorize(daily)
    last3 = sum(w[-3:]) / max(1, len(w[-3:])) if w else 0.0
    prev3 = sum(w[-6:-3]) / max(1, len(w[-6:-3])) if len(w) >= 6 else 0.0
    momentum = math.log1p(last3) - math.log1p(prev3)

    s = max(-0.05, min(0.10, slope))
    if len(aw) < 5 or s <= 0.005:
        gain30 = last3 * 30.0
    else:
        gain30 = last3 * (math.exp(30 * s) - 1.0) / (math.exp(s) - 1.0)
    model = math.log(max(visits + gain30, 1.0) / BREAKOUT_TARGET)
    return {
        "slope": slope,
        "level": math.log1p(last3),
        "momentum": momentum,
        "session": sess,
        "model": model,
        "last3": last3,
    }


def _rank_norm(items, key):
    order = sorted(items, key=lambda f: (-f[key], f["id"]))
    n = len(order)
    ranks = {}
    for i, f in enumerate(order):
        ranks[f["id"]] = 1.0 - i / max(1, n - 1) if n > 1 else 0.5
    return ranks


def predict(games):
    if not isinstance(games, list):
        return []
    seen = set()
    feats = []
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if gid is None:
            continue
        gid = str(gid)
        if not gid or gid in seen:
            continue
        seen.add(gid)
        visits = _num(game.get("visits"), 0.0)
        if visits >= VISITS_CAP:
            continue
        f = _features(game)
        f["id"] = gid
        feats.append(f)
    if not feats:
        return []

    # Dead-week gate: no plausible breakout anywhere in a large snapshot.
    if len(feats) >= GATE_MIN_ELIGIBLE:
        strong = sum(1 for f in feats if f["model"] >= 0 and f["momentum"] >= 0.1)
        best_model = max(f["model"] for f in feats)
        if strong < GATE_MIN_STRONG and best_model < GATE_MAX_MODEL:
            return []

    r_slope = _rank_norm(feats, "slope")
    r_level = _rank_norm(feats, "level")
    r_mom = _rank_norm(feats, "momentum")
    r_sess = _rank_norm(feats, "session")
    for f in feats:
        f["score"] = (W_SLOPE * r_slope[f["id"]] + W_LEVEL * r_level[f["id"]]
                      + W_MOMENTUM * r_mom[f["id"]] + W_SESSION * r_sess[f["id"]])
    feats.sort(key=lambda f: (-f["score"], f["id"]))
    top = feats[0]["score"]
    picks = [f for f in feats if f["score"] >= top - TOP_DELTA]
    if len(picks) < MIN_PICKS:
        picks = feats[:MIN_PICKS]
    return [f["id"] for f in picks[:MAX_PICKS]]


def _answer_for(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except Exception:
        return []
    games = payload.get("games") if isinstance(payload, dict) else None
    try:
        return predict(games)
    except Exception:
        return []


def _write(path, picks):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    except Exception:
        pass
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}, separators=(",", ":")) + "\n")
    # The grader reads /output as another user: output files must be 0644.
    try:
        os.chmod(path, 0o644)
    except Exception:
        pass


def _resolve_dir(env_name, *fallbacks):
    """Mount points: the docker driver mounts /input and /output, while the
    process driver passes them as MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR."""
    value = os.environ.get(env_name)
    if value and os.path.isdir(value):
        return value
    for fb in fallbacks:
        if os.path.isdir(fb):
            return fb
    return fallbacks[0] if fallbacks else None


def main(argv):
    if len(argv) >= 3:
        _write(argv[2], _answer_for(argv[1]))
        return 0
    in_dir = _resolve_dir("MAKEFUN_INPUT_DIR", "/input", "input")
    out_dir = _resolve_dir("MAKEFUN_OUTPUT_DIR", "/output", "output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        case_id = name[:-3]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, case_id + ".out")
        _write(out_path, _answer_for(in_path))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
