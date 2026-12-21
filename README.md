# What Pairwise Accuracy Misses in a Language Model Intervention

[Read the paper · 8 pages](paper/report.pdf) · [Supplement · 13 pages](paper/supplement.pdf) · [Inspect the data](data/) · [Reproduce the results](#reproduce-the-results)

Qwen3-4B sees sixteen films and three clues, *cowboy, pixar, rescue*. It prefers **Toy Story** to **Finding Nemo**. Its answer is **Titanic**.

We double the outputs of eight attention heads. Toy Story rises from 23.4% to 75.2% of the probability on the board and moves into first place. A test that only compares Toy Story with Finding Nemo gives the model full credit both times.

[![Toy Story passes Titanic while staying ahead of Finding Nemo. Five of 48 top-1 answers improve and every pairwise decision stays the same.](paper/movies.svg)](paper/movies.svg)

On the first 48 prompts, the model beats its paired rival on **exactly the same 43**. Correct answers rise from **33 to 38**. [All five corrections](paper/runner-up.svg) displaced a third name. [Inspect the answers](data/clues.csv) or [compare all sixteen scores](data/scores.csv).

## What does the intervention change?

On **six new boards** the same eight heads improve the target’s log odds against its rival more than any of 19 layer-matched controls. Yet the model gives fewer correct answers. Could it recover by swapping its answers within each pair of clues?

| Qwen3-4B on 96 new prompts | Unedited | Eight heads doubled |
| --- | ---: | ---: |
| Target beats rival | 72 | 72 |
| Target ranks first | 46 | 44 |
| First choice is correct for either prompt in the pair | 60 | 53 |
| Best possible number correct after swaps within pairs | 51 | 45 |

The last row gives each pair whichever assignment scores better. **The ceiling falls on every leave-one-board-out comparison.** Comparing the edited ceiling of 45 with the actual 46 unedited hits is more fragile. That gap reverses without Elements. [See the bounds, p. 7](paper/report.pdf#page=7).

### Where this builds on earlier work

The gap between pairwise and top-1 accuracy has a direct precedent. In [Xu's OLMo experiment](https://github.com/skydancerosel/spectral-probe-circuits/blob/a8c95b6d34a0b3f1c354eb3694e18dcd9d1d7444/cross_architecture/results/ioi/olmo_ioi.json#L13-L33), removing nine heads left pairwise wins at 500/500 while correct top-ranked tokens rose from 439 to 470. We measure **how much of an intervention’s gain depends on matching each prediction to the right prompt**. We also test which head outputs carry the change in the log-odds margin.

Replace *cowboy* with *clownfish*. The answer should now be Finding Nemo. This is a two-item [contrast set](https://aclanthology.org/2020.findings-emnlp.117/). Hold both distributions over films fixed and score the matched and swapped answers. [Work through the example, p. 2](paper/report.pdf#page=2). On the original prompts, doubling the heads saves 0.913 nats of log loss. Assign the predictions to clues by a fair coin toss and the same edit costs 0.623 nats. Changing confidence alone can do this, so we also check ranks and fit a temperature on other topics. [See the confidence check, p. 5](paper/report.pdf#page=5).

### Activation patching

In the 4B model, doubling four earlier heads produces 92.5% of the eight-head increase in the log-odds margin. Doubling four later heads alone adds just 0.065 nats. Yet restoring their original outputs during the early edit removes 0.517 nats. The reverse exchange adds 0.519. The first patch loses China. The other corrects Toy Story from a near tie in the rerun. [Follow the activation swaps, p. 3](paper/report.pdf#page=3).

[![Of eight heads, doubling 21.19 gives the largest margin gain. Patching the four late outputs adds 0.519 nats in one direction and removes 0.517 in the other.](paper/mechanisms.svg)](paper/mechanisms.svg)

### Generalization to six additional boards

We kept the 4B heads fixed. We used the original 48 prompts to select a separate set for Qwen3-1.7B. On 96 new prompts, each model's selected eight heads beat all 19 layer-matched groups on the raw margin on every board. After temperature scaling, they lead on four of six boards each and on the average across all six. Of twelve top-1 corrections and regressions per model, eight in 4B and ten in 1.7B leave pairwise status unchanged.

[![The selected 4B group ranks first by scaled margin, ninth by rank benefit and tied for thirteenth by hits. The selected 1.7B group ranks first on all three measures.](paper/controls_ood.svg)](paper/controls_ood.svg)

| On the same six boards | Pairwise wins | Correct answers | Rank by scaled margin | Rank by positions gained from matching | Rank by hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B | 72 → 72 | 46 → 44 | 1st | 9th | Tied 13th |
| Qwen3-1.7B | 51 → 58 | 10 → 14 | 1st | 1st | 1st |

Each line follows a group of eight heads. The [breakdown by board](paper/boards.svg) shows that all four net gains for 1.7B come from one Sports roll. Each selected group leads on scaled margin after every single-board omission. The 1.7B group leads outright on hits in only two of six omissions. [Compare the three measures, p. 5](paper/report.pdf#page=5) or [see every omission and temperature check, supplement p. 12](paper/supplement.pdf#page=12).

### Expected payoff and rule changes

We ablate head 32.0 in Qwen3-4B on 144 Food bets. The model chooses the highest-paying option in expectation 63 times, up from 41. Randomly swapping the two bets within each pair preserves 99.55% of the gain in expected payout. The average hides offsetting changes in the benefit of matching. Eight pairs improve, seven worsen and 57 stay the same.

[![Observed hit changes split into changes under random assignment and changes in the matching benefit. The worst edited payout is 2.691, above the best unedited payout of 2.431. Both fall short of 2.850 for backing the most tickets.](paper/bounds.svg)](paper/bounds.svg)

Even if every swap favours the original bets and hurts the edited bets, **70.3% of the observed gain still remains**. This holds in aggregate over the 72 pairs. The upper bound of 2.774 applies only to swapping bets within the same presentation. Allowing exchanges across layouts with the same favourite raises it to 2.909.

Ignoring Fish predicts 141 of 144 edited choices. Also adding a constant to Cake's original log score predicts 143. This second check was suggested by the errors. Its one coefficient comes from the discovery split. [Read the worked example, p. 6](paper/report.pdf#page=6) · [Inspect the reranking check, supplement p. 9](paper/supplement.pdf#page=9) · [Check the bets](data/bets.csv).

The evidence covers two sizes of one model family and authored prompts. The study measures private answers and bets. It leaves open whether the interventions help a player win a game.

## Reproduce the results

Run from the repository root with Python 3.11 or later. Both commands work offline with the standard library.

```sh
python3 reproduce.py
python3 -m unittest discover -s tests -v
```

The first command checks all 23 tables and ten generated figures. [Rebuild the PDFs or export the data](data/README.md#verification). The [release](https://github.com/wcook04/pairwise-accuracy/releases/tag/v1.6.0) includes the model outputs and inference scripts as separate downloads.

| Directory | Contents |
| --- | --- |
| [paper/](paper/) | Short paper, supplement, LaTeX sources, ten generated figures, two archived plots and calculated table values |
| [data/](data/) | Seventeen CSVs, a [data dictionary](data/README.md) and the [experiment design](data/design.json) |
| [analysis/](analysis/) | [Clues](analysis/clues.py), [bets](analysis/bets.py), [scoring](analysis/audit.py), [comparisons](analysis/extensions.py), [figures](analysis/figures.py) and [archive export](analysis/export.py) |
| [tests/](tests/) | Numerical checks, examples, input hashes and release layout |

Will Cook · [Citation](CITATION.cff) · [Apache 2.0](LICENSE) · [Credits](NOTICE) · [Original study](https://github.com/wcook04/chameleon-active-design/tree/v0.1.1)

For corrections, open an issue with the affected row and command or send a pull request with a regression test.
