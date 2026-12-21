# What Pairwise Accuracy Misses in a Language Model Intervention

[Read the paper · 8 pages](paper/report.pdf) · [Supplement · 13 pages](paper/supplement.pdf) · [Inspect the data](data/) · [Reproduce the results](#reproduce-the-results)

Which of sixteen films fits the clues *cowboy, pixar, rescue*? The answer is **Toy Story**. Change *cowboy* to *clownfish* and the answer becomes **Finding Nemo**.

On the first prompt, Qwen3-4B ranks Toy Story above Finding Nemo. It passes a test that compares those two films. Its first choice is **Titanic**.

Doubling the outputs of eight attention heads raises Toy Story’s probability among the sixteen films from 23.4% to 75.2%. It overtakes Titanic. The pairwise test gives the model the same score before and after the correction.

[![Toy Story passes Titanic while staying ahead of Finding Nemo. Five of 48 top-1 answers improve and every pairwise decision stays the same.](paper/movies.svg)](paper/movies.svg)

Across 48 prompts, the model wins **exactly the same 43 pairwise comparisons** before and after the intervention. Its first choice is correct **38 times, up from 33**. In [all five corrections](paper/runner-up.svg), the correct answer overtakes a third option. [Inspect the answers](data/clues.csv) or [compare all sixteen scores](data/scores.csv).

## Which intervention works best?

[Zhang and Nanda](https://proceedings.iclr.cc/paper_files/paper/2024/file/06a52a54c8ee03cd86771136bc91eb1f-Paper-Conference.pdf) showed that the choice of metric affects which components appear important in activation patching. In [Xu’s OLMo experiment](https://github.com/skydancerosel/spectral-probe-circuits/blob/a8c95b6d34a0b3f1c354eb3694e18dcd9d1d7444/cross_architecture/results/ioi/olmo_ioi.json#L13-L33), ablating nine heads raised the number of correct first choices from 439 to 470 while pairwise accuracy stayed at 500/500.

We ask how the two criteria rank the same interventions. In each of two Qwen3 models, we select eight heads and compare them with 19 groups of eight heads from the same layers. We double one group at a time and score all sixteen answers on 96 new prompts.

The **pairwise margin** measures how strongly the model prefers the correct answer to the answer for the paired prompt. We measure this in log odds. **Top-1 accuracy** is the fraction of prompts where the correct answer ranks first. The middle column of the figure uses **rank benefit**, the average number of places the correct answer gains when we match predictions to their own prompts instead of assigning them randomly within a pair.

[![The selected 4B group ranks first by scaled margin, ninth by rank benefit and tied for thirteenth by hits. The selected 1.7B group ranks first on all three measures.](paper/controls_ood.svg)](paper/controls_ood.svg)

| On 96 new prompts | Pairwise wins | Correct first choices | Rank by scaled margin | Rank by accuracy |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B | 72 → 72 | 46 → 44 | 1st | Tied 13th |
| Qwen3-1.7B | 51 → 58 | 10 → 14 | 1st | 1st |

In **Qwen3-4B**, the selected group increases the margin more than any control. It corrects five answers but introduces seven errors. Two control groups each give 49 correct answers, five more than the selected group.

In **Qwen3-1.7B**, the selected group ranks first by both criteria. The [net gain of four](paper/boards.svg) comes from the same two answers, Rowing and Swimming, each tested with two clue orders. All four replaced Golf. We selected heads separately for each model using different procedures.

A more confident model can have a larger margin without changing its first choice. We therefore [fit a temperature on other boards](paper/report.pdf#page=5). Both selected groups still rank first by average margin, even when we [leave out any one board](paper/supplement.pdf#page=12).

## Why did accuracy fall in Qwen3-4B?

We construct [contrast sets](https://aclanthology.org/2020.findings-emnlp.117/) of two prompts with different correct answers. We keep the model’s predictions fixed and score them twice, once in their original order and once after swapping them. [Work through the film example on page 2](paper/report.pdf#page=2).

| Qwen3-4B on 96 new prompts | Original model | Eight heads doubled |
| --- | ---: | ---: |
| First choice is correct for this prompt | 46 | 44 |
| First choice is correct for the other prompt | 14 | 9 |
| First choice is correct for either prompt | 60 | 53 |
| Most correct answers possible by swapping within pairs | 51 | 45 |

After doubling, the model more often chooses an answer that is wrong for **both** prompts. Choosing the better order for every pair would raise the score from 44 to just 45. This maximum falls in [all six tests that omit one board](paper/report.pdf#page=7).

## Which heads contribute to the change in margin?

On the original 48 prompts, doubling the four earlier heads alone produces 92.5% of the increase in margin from doubling all eight. Doubling the four later heads alone changes the margin by just 0.065 nats.

Can the later heads still carry some of the effect of doubling the earlier heads? We tested this by copying the later heads’ outputs between two runs of the same prompt. Copying from the run with the earlier heads doubled into the original model increases the margin by 0.519 nats and changes Titanic to Toy Story. Copying in the opposite direction decreases it by 0.517 nats and changes a correct China to Japan. Titanic and Toy Story were nearly tied in this rerun. [See the patching experiment on page 3](paper/report.pdf#page=3).

[![Of eight heads, doubling 21.19 gives the largest margin gain. Patching the four late outputs adds 0.519 nats in one direction and removes 0.517 in the other.](paper/mechanisms.svg)](paper/mechanisms.svg)

## Does a higher payout mean the model adapts to the rules?

We ask Qwen3-4B to bet on a food. In [one example](paper/report.pdf#page=6), Pizza is the best bet when a miss pays nothing. Cake is best when a miss pays three. We change only that payment within each pair.

Setting the output of head 32.0 to zero increases the number of optimal bets from **41 to 63 out of 144**. The model picks the best bet under both rules in **one of 72 pairs**. Randomly swapping the bets within each pair preserves 99.55% of the increase in expected payout on average.

[![Observed hit changes split into changes under random assignment and changes in the matching benefit. The worst edited payout is 2.691, above the best unedited payout of 2.431. Both fall short of 2.850 for backing the most tickets.](paper/bounds.svg)](paper/bounds.svg)

Before ablation, the model chose Fish on 45 prompts. Afterwards it never chose Fish. Simply removing Fish from the original ranking predicts 141 of the 144 bets after ablation. Giving Cake a fixed increase as well predicts 143. We devised this check after seeing the errors. [Inspect the calculation](paper/supplement.pdf#page=9) or [check the bets](data/bets.csv).

These experiments cover two sizes of one model family on hand-written prompts. We measured private guesses and bets. Whether these interventions help a player win a game remains open.

## Reproduce the results

Run from the repository root with Python 3.11 or later. Both commands work offline with the standard library.

```sh
python3 reproduce.py
python3 -m unittest discover -s tests -v
```

The first command checks all 23 tables and ten generated figures. [Rebuild the PDFs or export the data](data/README.md#verification). The [release](https://github.com/wcook04/pairwise-accuracy/releases/tag/v1.7.0) includes the model outputs and inference scripts as separate downloads.

| Directory | Contents |
| --- | --- |
| [paper/](paper/) | Short paper, supplement, LaTeX sources, ten generated figures, two archived plots and calculated table values |
| [data/](data/) | Seventeen CSVs, a [data dictionary](data/README.md) and the [experiment design](data/design.json) |
| [analysis/](analysis/) | [Clues](analysis/clues.py), [bets](analysis/bets.py), [scoring](analysis/audit.py), [comparisons](analysis/extensions.py), [figures](analysis/figures.py) and [archive export](analysis/export.py) |
| [tests/](tests/) | Numerical checks, examples, input hashes and release layout |

Will Cook · [Citation](CITATION.cff) · [Apache 2.0](LICENSE) · [Credits](NOTICE) · [Original study](https://github.com/wcook04/chameleon-active-design/tree/v0.1.1)

For corrections, open an issue with the affected row and command or send a pull request with a regression test.
