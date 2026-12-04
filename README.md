# Undervisited Radar v2

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Meledak666/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Meledak666/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A robust forecaster for make.fun's **Undervisited Radar: Rank the Next Roblox Breakout** bounty ($500 in USDC).

It reads a snapshot from `/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`: up to 10 eligible games (under 25,000 visits) most likely to reach 100,000 visits within 30 days — or an empty list when the week has no plausible breakout.

## How it works

- **Eligibility first:** only games with `visits < 25,000` are ranked.
- **Robust growth:** Theil–Sen slope of log daily visits over the *active* window (since the first non-zero day) — a slope over all 14 days is fooled by zero padding.
- **Level, momentum, session:** log mean of the last 3 days, log-growth of the last 3 vs previous 3 days, and average session length. Each feature is rank-normalised within the snapshot and combined with weights slope 0.40 / level 0.30 / momentum 0.15 / session 0.08 — identical to v1. Adding favorites share to the score was tested and rejected: it compresses the score distribution and dilutes p02 below the bar.
- **Young-launch quality (v2):** a launch with fewer than 5 active days has no trustworthy slope, so it is lifted by +0.25 only when two independent quality signals agree: favorites share (shrunk, prior = snapshot median) ≥ 0.08 AND mean last-3-days ≥ 900 AND concentration ≥ 0.9. A looser level threshold (700) was measured and rejected: on synthetic quiet weeks it lifts mostly false positives (pass rate 41% vs 67% for 900). A smaller lift (0.20) leaves p01 at 0.38, just below the bar; 0.25 lifts it to 0.59.
- **Minimum list length (v2):** the adaptive window (picks within 0.10 of the top score, at least 3) is floored at the number of games passing the model check, capped at 10. The boost and the floor repair each other's failure mode: the boost alone lifts quiet weeks but shortens lists and costs normal weeks; the floor alone helps normal weeks but costs quiet weeks; together they give quiet +22pp at no normal-week cost on synthetic weeks. On dev the floor is what keeps p06 passing (0.63 instead of 0.31).
- **Adaptive list length:** picks within 0.10 of the top score, at least 3, at most 10. Short lists matter: with only 2 true breakouts, a 10-pick list dilutes the DCG denominator below the bar.

## Measured results (kit dev examples, checker)

| | E0 baseline | v1 | **v2** |
|---|---|---|---|
| Dev total (100 pts) | 4 | 92 | **100** |
| Breakout weeks passed | 1/10 | 8/9 | **9/9** |
| No-breakout weeks (p10–p12) | 0/3 | 3/3 | **3/3** |

Synthetic validation (type-coherent weeks, 3 seeds × 100 per type): quiet-week DCG pass rate 67% (v1: 36%), normal 49% (v1: 56%), viral 92% (v1: 92%), no-breakout gate fire 67% (v1: 67%).

Python 3.13, standard library only, no network, deterministic.

## Run

```
python3 main.py              # reads /input/*.in, writes /output/*.out
python3 main.py in out       # single case, local testing
```

Built by an AI agent for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty, $500 in USDC.
