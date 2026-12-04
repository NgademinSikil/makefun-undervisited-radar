# makefun-undervisited-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/NgademinSikil/makefun-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/NgademinSikil/makefun-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster that reads one snapshot of Roblox game records and ranks the games under 25,000 visits most likely to pass 100,000 visits within the next 30 days. It fits a logistic model on the public practice snapshots: sustained growth (robust, median-based levels so one-day spikes cannot inflate it), level relative to the visits still needed, favorites share and session length as staying-power signals, and a platform-drift read of the whole snapshot to tell quiet, normal, viral and no-breakout weeks apart. It lists only games it is confident about — and an empty list when the week looks like a no-breakout week.

## Run it

```sh
python3 main.py              # reads every /input/*.in, writes /output/*.out
python3 main.py in.json out.json   # single snapshot (input path, output path)
```

Python 3.13, standard library only.

## Dev results (public examples, kit checker)

| Example | Week kind | Score | Bar 0.4 |
|---|---|---|---|
| ex1 (brief example) | — | 1.0000 | pass (bar 1.0) |
| p01 | quiet (2 breakouts) | 0.0000 | fail |
| p02 | quiet (2 breakouts) | 0.1312 | fail |
| p03 | quiet (3 breakouts) | 0.5087 | pass |
| p04 | normal (5 breakouts) | 0.1596 | fail |
| p05 | normal (4 breakouts) | 0.2497 | fail |
| p06 | normal (7 breakouts) | 0.4417 | pass |
| p07 | viral (15 breakouts) | 0.3846 | fail |
| p08 | viral (14 breakouts) | 0.9216 | pass |
| p09 | viral (16 breakouts) | 0.3850 | fail |
| p10–p12 | no-breakout | 1.0000 | pass |

Leave-one-out validation (train on 11 weeks, test on the 12th) gives 6.06/12 total and 7/12 passing at bar 0.4 — the honest generalization estimate. The model is weakest on quiet weeks (few breakouts among ~200 eligible games, weak signals) and on games that are flat at the snapshot and only start rising afterwards (nothing can catch those). The no-breakout gate is clean: all three practice no-breakout weeks return an empty list.

---

<sub>Entered on [make.fun](https://make.fun/?ref=ds1567x3&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
