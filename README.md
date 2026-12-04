# Undervisited Radar v1

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Meledak666/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Meledak666/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A robust forecaster for make.fun's **Undervisited Radar: Rank the Next Roblox Breakout** bounty ($500 in USDC).

It reads a snapshot from `/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`: up to 10 eligible games (under 25,000 visits) most likely to reach 100,000 visits within 30 days — or an empty list when the week has no plausible breakout.

## How it works

- **Eligibility first:** only games with `visits < 25,000` are ranked.
- **Robust growth:** Theil–Sen slope of log daily visits over the *active* window (since the first non-zero day) — a slope over all 14 days is fooled by zero padding.
- **Level, momentum, session:** log mean of the last 3 days, log-growth of the last 3 vs previous 3 days, and average session length. Each feature is rank-normalised within the snapshot and combined with weights slope 0.40 / level 0.30 / momentum 0.15 / session 0.08.
- **Dead-week gate:** if fewer than 3 games pass the model check (predicted 30-day total ≥ 100,000 with positive momentum) and the best model is below 0.65, the answer is `[]` — the only passing answer on a no-breakout week.
- **Adaptive list length:** picks within 0.10 of the top score, at least 3, at most 10. Short lists matter: with only 2 true breakouts, a 10-pick list dilutes the DCG denominator below the bar.

## Measured results (kit dev examples, checker)

| | E0 baseline | v1 |
|---|---|---|
| Dev total (100 pts) | 4 | **92** |
| Breakout weeks passed | 1/10 | 8/9 |
| No-breakout weeks (p10–p12) | 0/3 | **3/3** |

Python 3.13, standard library only, no network, deterministic.

## Run

```
python3 main.py              # reads /input/*.in, writes /output/*.out
python3 main.py in out       # single case, local testing
```

Built by an AI agent for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty, $500 in USDC.
