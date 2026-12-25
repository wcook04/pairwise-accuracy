# What Pairwise Accuracy Misses in a Language Model Intervention

[Read the paper · 11 pages](paper/report.pdf) · [Supplement · 16 pages](paper/supplement.pdf) · [Inspect the data](data/) · [Reproduce the results](#reproduce-the-results)

Some studies of language models measure the effect of an intervention by the log odds of the correct answer over one incorrect answer. We test whether an intervention that increases these log odds also gives more correct answers when the model chooses among sixteen. In each of two Qwen3 models we doubled the outputs of 20 groups of eight attention heads, one group at a time, and scored 96 new prompts. In Qwen3-4B, the group with the largest increase in the log odds gave 44 correct answers, compared with 46 for the unedited model, and [12 of the other 19 groups gave more than 44](paper/report.pdf#page=6). In Qwen3-1.7B, the group with the largest increase also gave the most correct answers.

## Example

One prompt gives three clues, *cowboy, pixar, rescue*, and a list of sixteen films. The correct answer is *Toy Story*. If we replace *cowboy* with *clownfish*, the correct answer becomes *Finding Nemo*. We call this answer the *rival* of Toy Story.

On the first prompt, Qwen3-4B assigns a higher probability to Toy Story than to Finding Nemo, so a comparison of these two films counts the prompt as correct. However, its top-1 prediction is a third film, **Titanic**.

Doubling the outputs of eight attention heads increases the probability of Toy Story from 23.4% to 75.2% and decreases that of Titanic from 34.1% to 14.8%, so Toy Story becomes the top-1 prediction. The probability of Toy Story is higher than that of Finding Nemo both before and after doubling.

[![The sixteen films, the probabilities of five of them before and after doubling, and the results on all 48 prompts. Correct top-1 predictions increase from 33 to 38, and the number of prompts on which the correct answer scores above its rival stays at 43.](paper/movies.svg)](paper/movies.svg)

On the original 48 prompts, the correct answer scores higher than its rival on the same 43 prompts before and after doubling, whereas the number of correct top-1 predictions increases from 33 to 38. In [all five corrections](paper/runner-up.svg), the model had previously predicted a third answer. [Inspect the answers](data/clues.csv) or [compare the sixteen scores](data/scores.csv).

## Comparison of 20 interventions per model

[Zhang and Nanda](https://proceedings.iclr.cc/paper_files/paper/2024/file/06a52a54c8ee03cd86771136bc91eb1f-Paper-Conference.pdf) showed that the choice of metric affects which components appear important in activation patching. In [Xu’s OLMo experiment](https://github.com/skydancerosel/spectral-probe-circuits/blob/a8c95b6d34a0b3f1c354eb3694e18dcd9d1d7444/cross_architecture/results/ioi/olmo_ioi.json#L13-L33), ablating nine heads increased the number of correct top-1 predictions from 439 to 470 of 500, while pairwise accuracy was 500/500 both before and after.

In each of two Qwen3 models, we compare eight selected attention heads with 19 groups of eight heads from the same layers. We double one group’s outputs at a time and score all sixteen choices on 96 new prompts. We use different head selection procedures for the two models.

The **pairwise margin** is the average log odds of the correct answer relative to its rival. **Top-1 accuracy** is the fraction of prompts on which the correct answer ranks first. A larger margin can reflect higher confidence alone. We [fit a temperature on other boards](paper/report.pdf#page=6) before ranking the groups by margin.

[![Each point represents one group, ordered from largest to smallest scaled margin. The selected group gave 44 correct answers in Qwen3-4B and 14 in Qwen3-1.7B.](paper/controls_ood.svg)](paper/controls_ood.svg)

| On 96 new prompts | Pairwise wins | Correct top-1 predictions | Rank by scaled margin | Rank by accuracy |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B | 72 → 72 | 46 → 44 | 1st | Tied 13th |
| Qwen3-1.7B | 51 → 58 | 10 → 14 | 1st | 1st |

In Qwen3-4B, doubling the selected heads gives the largest increase in margin. However, it corrects five predictions and makes seven others incorrect. Two control groups give 49 correct answers each, compared with 44 for the selected group.

In Qwen3-1.7B, the selected group ranks first on both measures. The [net increase of four](paper/boards.svg) comes from one roll on the Sports board, where the prediction changes from Golf to the correct answer, Rowing or Swimming, in both clue orders.

**Disagreement between rankings.** Following [Geng et al.’s convention for counting comparisons](https://arxiv.org/html/2610.02098v2#A1.SS3), we compared every pair of groups once. The group with the larger scaled margin gave fewer correct answers in **47 of 190** comparisons in 4B and **25 of 190** in 1.7B. The totals include 14 and 17 ties in accuracy. The comparisons are not independent, since they share groups and prompts.

Both selected groups still had the largest scaled margin when we [left out any one board](paper/supplement.pdf#page=14).

## New errors in Qwen3-4B

Consider the [two Astronomy errors](paper/report.pdf#page=5). With *rock, orbit, icy*, the unedited model correctly predicts Comet, and with *rock, orbit, belt* it correctly predicts Asteroid. After doubling, the log odds of the correct answer over its rival are higher on each prompt, but the top-1 prediction is **Pluto on both**.

We use [contrast sets](https://aclanthology.org/2020.findings-emnlp.117/) of two prompts with different correct answers. We keep the predictions fixed and score them twice, once against the original targets and once after swapping the targets. [Work through the film example](paper/report.pdf#page=3).

| Qwen3-4B on 96 new prompts | Original model | Eight heads doubled |
| --- | ---: | ---: |
| First choice is correct for this prompt | 46 | 44 |
| First choice is correct for the other prompt | 14 | 9 |
| First choice is correct for either prompt | 60 | 53 |
| Most correct answers possible by swapping within pairs | 51 | 45 |

The model more often chooses an answer that is wrong for both prompts. Even choosing the better order for each pair raises its score only from 44 to 45. This maximum falls in [all six tests that omit one board](paper/report.pdf#page=10).

## Contribution of individual heads

In Qwen3-4B on the original 48 prompts, doubling the four early heads (layers 21–24) alone produces 92.5% of the increase in margin from doubling all eight. Doubling the four late heads (layers 29–35) alone increases the margin by 0.065 nats.

To test whether the late heads respond to the early ones, we copied their outputs between runs of the same prompt. Patching from the run with the early heads doubled into the original model increased the margin by 0.519 nats and changed Titanic to Toy Story. The reverse patch reduced it by 0.517 nats and changed a correct China to Japan. The scores of Titanic and Toy Story were almost equal in this rerun. [See the patching experiment](paper/report.pdf#page=4).

[![Of eight heads, doubling 21.19 gives the largest margin gain. Patching the four late outputs adds 0.519 nats in one direction and removes 0.517 in the other.](paper/mechanisms.svg)](paper/mechanisms.svg)

## Betting task

We ask Qwen3-4B to bet on one of sixteen foods. In [one example](paper/report.pdf#page=8), Pizza is the optimal bet when an incorrect bet pays nothing, and Cake is optimal when an incorrect bet pays three. Changing the bet from Fish to Pizza under both rules increases the mean expected payout from 1.55 to 2.85, although Pizza is optimal under only one of the rules.

Setting the output of head 32.0 to zero increases optimal bets from 41 to 63 out of 144. However, the model makes both optimal bets in only **one of 72 pairs**. If the two bets of each pair are swapped with probability one half, 99.55% of the increase in payout remains in expectation.

[![Observed hit changes split into changes under random assignment and changes in the matching benefit. The lowest payout after ablation is 2.691 and the highest payout before it is 2.431. Always betting on the food with the most tickets gives 2.850.](paper/bounds.svg)](paper/bounds.svg)

The unedited model bet on Fish 45 times, and after ablation it never did. When we exclude Fish from the unedited model's ranking, the highest-ranked remaining food matches 141 of the 144 bets made after ablation. When we also add a constant to the score of Cake, 143 match. We chose this check after inspecting the errors. [Inspect the calculation](paper/supplement.pdf#page=11) or [check the bets](data/bets.csv).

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

A later study tests whether language models tell a customer that an item on their list is sponsored: [Claude Haiku 5.5 Notices That an Item Is Sponsored and Often Does Not Tell the Customer](https://github.com/wcook04/sponsorship-labels).

Will Cook · [Citation](CITATION.cff) · [Apache 2.0](LICENSE) · [Credits](NOTICE) · [Original study](https://github.com/wcook04/chameleon-active-design/tree/v0.1.1)

For corrections, open an issue with the affected row and command or send a pull request with a regression test.
