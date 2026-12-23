# What Pairwise Accuracy Misses in a Language Model Intervention

[Read the paper · 8 pages](paper/report.pdf) · [Supplement · 13 pages](paper/supplement.pdf) · [Inspect the data](data/) · [Reproduce the results](#reproduce-the-results)

We compared 20 groups of attention heads per model on 96 prompts. In Qwen3-4B, one group gave the largest increase in the average log odds of the correct answer over its rival. By top-1 accuracy among all sixteen choices, that group [tied for thirteenth](paper/report.pdf#page=5). In Qwen3-1.7B, one group ranked first on both measures.

## Example

One prompt gives the clues *cowboy, pixar, rescue* and sixteen films. The correct answer is *Toy Story*. Replacing *cowboy* with *clownfish* changes the correct answer to *Finding Nemo*.

On the first prompt, Qwen3-4B assigns a higher probability to Toy Story than to Finding Nemo, so a pairwise comparison counts the prompt as correct. Its top-1 prediction is **Titanic**.

Doubling the outputs of eight attention heads raises Toy Story’s probability among the sixteen films from 23.4% to 75.2%. Toy Story then ranks above Titanic. It ranks above Finding Nemo both before and after doubling.

[![Toy Story passes Titanic while staying ahead of Finding Nemo. Five of 48 top-1 answers improve and every pairwise decision stays the same.](paper/movies.svg)](paper/movies.svg)

On the original 48 prompts, Qwen3-4B wins the same 43 pairwise comparisons before and after doubling. The number of correct first choices rises from 33 to 38. In [all five corrections](paper/runner-up.svg), the target moves above a third answer. [Inspect the answers](data/clues.csv) or [compare the sixteen scores](data/scores.csv).

## Comparison of 20 interventions per model

[Zhang and Nanda](https://proceedings.iclr.cc/paper_files/paper/2024/file/06a52a54c8ee03cd86771136bc91eb1f-Paper-Conference.pdf) showed that the choice of metric affects which components appear important in activation patching. In [Xu’s OLMo experiment](https://github.com/skydancerosel/spectral-probe-circuits/blob/a8c95b6d34a0b3f1c354eb3694e18dcd9d1d7444/cross_architecture/results/ioi/olmo_ioi.json#L13-L33), ablating nine heads raised the number of correct first choices from 439 to 470 while pairwise accuracy stayed at 500/500.

In each of two Qwen3 models, we compare eight selected attention heads with 19 groups of eight heads from the same layers. We double one group’s outputs at a time and score all sixteen choices on 96 new prompts. We use different head selection procedures for the two models.

The **pairwise margin** is the average log odds of the correct answer relative to its rival. **Top-1 accuracy** is the fraction of prompts on which the correct answer ranks first. A larger margin can reflect higher confidence alone. We [fit a temperature on other boards](paper/report.pdf#page=5) before ranking groups by their margins.

[![Each point represents one group, ordered from largest to smallest scaled margin. The selected group gave 44 correct answers in Qwen3-4B and 14 in Qwen3-1.7B.](paper/controls_ood.svg)](paper/controls_ood.svg)

| On 96 new prompts | Pairwise wins | Correct first choices | Rank by scaled margin | Rank by accuracy |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B | 72 → 72 | 46 → 44 | 1st | Tied 13th |
| Qwen3-1.7B | 51 → 58 | 10 → 14 | 1st | 1st |

In Qwen3-4B, doubling the selected heads gives the largest increase in margin. It corrects five errors and introduces seven new ones. Two controls give 49 correct answers each, five more than the selected group.

In Qwen3-1.7B, the selected group ranks first on both measures. The [net gain of four](paper/boards.svg) comes from one Sports roll. The model changes Golf to Rowing or Swimming in both clue orders.

**Disagreement between rankings.** Following [Geng et al.’s convention for counting comparisons](https://arxiv.org/html/2610.02098v2#A1.SS3), we compared every pair of groups once. The group with the larger scaled margin gave fewer correct answers in **47 of 190** comparisons in 4B and **25 of 190** in 1.7B. The totals include 14 and 17 ties in accuracy. The same groups and prompts appear in many comparisons.

Both selected groups still ranked first by scaled margin when we [left out any one board](paper/supplement.pdf#page=12).

## New errors in Qwen3-4B

Consider the [two Astronomy errors](paper/report.pdf#page=4). With *rock, orbit, icy*, the model initially chooses Comet. With *rock, orbit, belt*, it chooses Asteroid. After doubling, the log odds of the correct answer over its rival are higher on each prompt, but **Pluto ranks first on both**.

We use [contrast sets](https://aclanthology.org/2020.findings-emnlp.117/) of two prompts with different correct answers. We keep the predictions fixed and score them twice, once against the original targets and once after swapping the targets. [Work through the film example](paper/report.pdf#page=2).

| Qwen3-4B on 96 new prompts | Original model | Eight heads doubled |
| --- | ---: | ---: |
| First choice is correct for this prompt | 46 | 44 |
| First choice is correct for the other prompt | 14 | 9 |
| First choice is correct for either prompt | 60 | 53 |
| Most correct answers possible by swapping within pairs | 51 | 45 |

The model more often chooses an answer that is wrong for both prompts. Even choosing the better order for each pair raises its score only from 44 to 45. This maximum falls in [all six tests that omit one board](paper/report.pdf#page=7).

## Contribution of individual heads

In Qwen3-4B on the original 48 prompts, doubling the four earlier heads alone produces 92.5% of the increase in margin from doubling all eight. Doubling the four later heads alone changes the margin by just 0.065 nats.

To test whether the later heads respond to the earlier ones, we copied their outputs between runs of the same prompt. Patching from the run with the earlier heads doubled into the original model increased the margin by 0.519 nats and changed Titanic to Toy Story. The reverse patch reduced it by 0.517 nats and changed a correct China to Japan. Titanic and Toy Story were nearly tied in this rerun. [See the patching experiment](paper/report.pdf#page=3).

[![Of eight heads, doubling 21.19 gives the largest margin gain. Patching the four late outputs adds 0.519 nats in one direction and removes 0.517 in the other.](paper/mechanisms.svg)](paper/mechanisms.svg)

## Betting task

We ask Qwen3-4B to bet on one of sixteen foods. In [one example](paper/report.pdf#page=6), Pizza is best when a miss pays nothing. Cake is best when a miss pays three. Switching from Fish to Pizza under both rules raises expected payout from 1.55 to 2.85 per bet, even though the model repeats the same bet.

Setting the output of head 32.0 to zero increases optimal bets from 41 to 63 out of 144. The model makes the best bet under both rules in **one of 72 pairs**. Randomly swapping the two bets in each pair with probability one half preserves 99.55% of the expected payout gain on average.

[![Observed hit changes split into changes under random assignment and changes in the matching benefit. The worst edited payout is 2.691, above the best unedited payout of 2.431. Both fall short of 2.850 for backing the most tickets.](paper/bounds.svg)](paper/bounds.svg)

Before ablation, the model chose Fish 45 times. Afterwards it never did. Removing Fish from the original ranking predicts 141 of the 144 new bets. Removing Fish and increasing Cake’s score by a constant predicts 143. We chose this check after seeing the errors. [Inspect the calculation](paper/supplement.pdf#page=9) or [check the bets](data/bets.csv).

These experiments cover two sizes of one model family on hand-written prompts. We measured private guesses and bets. Whether these interventions help a player win a game remains open.

## Reproduce the results

Run from the repository root with Python 3.11 or later. Both commands work offline with the standard library.

```sh
python3 reproduce.py
python3 -m unittest discover -s tests -v
```

The first command checks all 23 tables and ten generated figures. [Rebuild the PDFs or export the data](data/README.md#verification). The [release](https://github.com/wcook04/pairwise-accuracy/releases/tag/v1.9.0) includes the model outputs and inference scripts as separate downloads.

| Directory | Contents |
| --- | --- |
| [paper/](paper/) | Short paper, supplement, LaTeX sources, ten generated figures, two archived plots and calculated table values |
| [data/](data/) | Seventeen CSVs, a [data dictionary](data/README.md) and the [experiment design](data/design.json) |
| [analysis/](analysis/) | [Clues](analysis/clues.py), [bets](analysis/bets.py), [scoring](analysis/audit.py), [comparisons](analysis/extensions.py), [figures](analysis/figures.py) and [archive export](analysis/export.py) |
| [tests/](tests/) | Numerical checks, examples, input hashes and release layout |

Will Cook · [Citation](CITATION.cff) · [Apache 2.0](LICENSE) · [Credits](NOTICE) · [Original study](https://github.com/wcook04/chameleon-active-design/tree/v0.1.1)

For corrections, open an issue with the affected row and command or send a pull request with a regression test.
