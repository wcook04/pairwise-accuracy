# What Pairwise Accuracy Misses in a Language Model Intervention

[Read the paper · 8 pages](paper/report.pdf) · [Supplement · 12 pages](paper/supplement.pdf) · [Inspect the data](data/) · [Reproduce the results](#reproduce-the-results)

Qwen3-4B sees sixteen films and three clues, *cowboy, pixar, rescue*. It prefers **Toy Story** to **Finding Nemo**. Its answer is **Titanic**.

We double the outputs of eight attention heads. Toy Story rises from 23.4% to 75.2% of the probability on the board and moves into first place. A test that only compares Toy Story with Finding Nemo gives the model full credit both times.

[![The sixteen films and the top five. Toy Story passes Titanic while staying ahead of Finding Nemo.](paper/movies.svg)](paper/movies.svg)

On the first 48 prompts, the model beats its paired rival on **exactly the same 43**. Correct answers rise from **33 to 38**. [All five corrections](paper/runner-up.svg) displaced a third name. [Inspect the answers](data/clues.csv) or [compare all sixteen scores](data/scores.csv).

## What does the experiment add?

The gap between pairwise and top-1 accuracy has a direct precedent. In [Xu's OLMo experiment](https://github.com/skydancerosel/spectral-probe-circuits/blob/a8c95b6d34a0b3f1c354eb3694e18dcd9d1d7444/cross_architecture/results/ioi/olmo_ioi.json#L13-L33), removing nine heads left pairwise wins at 500/500 while correct top-ranked tokens rose from 439 to 470. Our experiments ask **what changes inside the model and how much the decision depends on the clue**.

Replace *cowboy* with *clownfish*. The answer should now be Finding Nemo. Keep the two predictions fixed and score both assignments of the answers. [Work through the example, p. 2](paper/report.pdf#page=2). On the original prompts, doubling the heads saves 0.913 nats of log loss. Assign the predictions to clues by a fair coin toss and the same edit costs 0.623 nats. Changing confidence alone can do this, so we also check ranks and fit a temperature on other topics. [See the confidence check, p. 5](paper/report.pdf#page=5).

**Which heads carry the effect?** In the 4B model, doubling four earlier heads produces 92.5% of the eight-head increase in the log-odds margin. Doubling four later heads alone adds just 0.065 nats. Yet restoring their original outputs during the early edit removes 0.517 nats. The reverse exchange adds 0.519. [Follow the activation swaps, p. 3](paper/report.pdf#page=3).

[![Keeping the early heads fixed, swap the four late outputs between the unedited and doubled runs. The swaps add 0.519 nats in one direction and remove 0.517 in the other.](paper/mechanisms.svg)](paper/mechanisms.svg)

**Does it recur on new boards?** On 96 new prompts, each model's selected eight heads beat all 19 layer-matched groups on the raw margin on every board. After temperature scaling, they lead on four of six boards each and on the average across all six. On Astronomy alone, the 4B model corrects three errors and makes two new ones.

[![Selected heads compared with the best control on each board. The 4B model loses hits on three boards. The entire net gain of four hits in the smaller model comes from Sports.](paper/boards.svg)](paper/boards.svg)

| On the same six boards | Pairwise wins | Correct answers | Rank by scaled margin | Rank by benefit of matching |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B | 72 → 72 | 46 → 44 | 1st | 9th |
| Qwen3-1.7B | 51 → 58 | 10 → 14 | 1st | 1st |

Each model has its own head selection and 19 comparison groups. The last column ranks the extra places gained by matching names to their own clues instead of assigning them at random. [Compare the three measures, p. 7](paper/report.pdf#page=7) or [see the numbers by board, supplement p. 6](paper/supplement.pdf#page=6).

**Can the model earn more without following a rule change?** In a separate betting task, zeroing one head adds 22 optimal bets in 144 decisions. Randomly reassigning bets to the payoff rules preserves **99.55% of the payout gain**. Simply ignoring Fish reproduces 141 of 144 edited bets. Even the best possible assignment of the edited choices earns 2.774 per bet, below the 2.850 from always choosing the food with the most tickets. [Read the worked example, p. 6](paper/report.pdf#page=6) or [check the bets](data/bets.csv).

[![Fish twice becomes Pizza twice. Across 72 pairs, the edited model repeats its bet 61 times, reverses the best bets ten times and gets both right once.](paper/betting.svg)](paper/betting.svg)

The evidence covers two sizes of one model family and authored prompts. The study measures private answers and bets. It leaves open whether the interventions help a player win a game.

## Reproduce the results

Run from the repository root with Python 3.11 or later. Both commands work offline with the standard library.

```sh
python3 reproduce.py
python3 -m unittest discover -s tests -v
```

The first command checks all 21 tables and nine generated figures. [Rebuild the PDFs or export the data](data/README.md#verification). The [release](https://github.com/wcook04/pairwise-accuracy/releases/tag/v1.3.0) includes the model outputs and inference scripts as separate downloads.

| Directory | Contents |
| --- | --- |
| [paper/](paper/) | Short paper, supplement, LaTeX sources, nine generated figures, two archived plots and calculated table values |
| [data/](data/) | Seventeen CSVs, a [data dictionary](data/README.md) and the [experiment design](data/design.json) |
| [analysis/](analysis/) | [Clues](analysis/clues.py), [bets](analysis/bets.py), [scoring](analysis/audit.py), [comparisons](analysis/extensions.py), [figures](analysis/figures.py) and [archive export](analysis/export.py) |
| [tests/](tests/) | Numerical checks, examples, input hashes and release layout |

Will Cook · [Citation](CITATION.cff) · [Apache 2.0](LICENSE) · [Credits](NOTICE) · [Original study](https://github.com/wcook04/chameleon-active-design/tree/v0.1.1)

For corrections, open an issue with the affected row and command or send a pull request with a regression test.
