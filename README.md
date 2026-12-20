# What Pairwise Accuracy Misses in a Language Model Intervention

[Read the paper · 7 pages](paper/report.pdf) · [Supplement · 12 pages](paper/supplement.pdf) · [Inspect the data](data/) · [Reproduce the results](#reproduce-the-results)

Qwen3-4B sees sixteen films and three clues, *cowboy, pixar, rescue*. It prefers **Toy Story** to **Finding Nemo**. Its answer is **Titanic**.

We double the contributions of eight attention heads. The model now answers **Toy Story**. Toy Story beats Finding Nemo before and after the edit.

| On the same 48 prompts | Before | After |
| --- | ---: | ---: |
| Beat the designated rival | 43 | 43 |
| Beat all fifteen rivals | 33 | 38 |
| Got both sides of a pair right | 12/24 | 15/24 |

All five corrections displaced a third name. [See the answers](data/clues.csv) or [compare the sixteen scores](data/scores.csv).

![Seven targets started in second place. None crosses zero against its paired rival. Five cross zero against the strongest competitor.](paper/runner-up.svg)

## Did the model use the clue?

Replace *cowboy* with *clownfish*. The answer should now be **Finding Nemo**. Keep the model's two predictions fixed, then toss a fair coin to decide whether to swap them. Scoring both possibilities tells us how much the original pairing helped.

On the 48 prompts, doubling the heads lowers log loss by **0.913 nats**. With the predictions reassigned at random, the same edit raises loss by **0.623 nats**. A change in confidence alone can produce this pattern. We therefore repeat the comparison after fitting a temperature on the other topics and also check the order of the answers.

| On six new boards, 96 prompts per model | Rival wins | Correct out of 96 | Rank by scaled log odds | Rank by answer order |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B | 72 → 72 | 46 → 44 | 1st | 9th |
| Qwen3-1.7B | 51 → 58 | 10 → 14 | 1st | 1st |

Each model has its own eight selected heads. The last two columns rank the improvement in matching predictions to clues against 19 groups of heads matched by layer. The 1.7B model's entire net gain in correct answers comes from Sports. [Compare the six boards in the supplement, p. 6](paper/supplement.pdf#page=6).

**Which heads matter?** On the original prompts, doubling four earlier 4B heads alone gives 92.5% of the increase in the raw log-odds contrast. Replacing the signals entering the later heads' output projection with their unedited values removes part of that increase. [See the activation swaps in the supplement, p. 7](paper/supplement.pdf#page=7).

**What if the gain survives a swap?** On a separate betting task, zeroing one head at the last prompt token adds 22 correct bets in 144 decisions. **99.55% of the payout gain survives** random reassignment to the two payoff rules. Simply removing Fish from the unedited ranking reproduces 141 of the 144 edited choices. [Check the bets](data/bets.csv).

These experiments use authored prompts and two related models. They measure individual guesses and bets. [Page 2 of the paper](paper/report.pdf#page=2) connects the comparison to [CausalGym](https://aclanthology.org/2024.acl-long.785/), [two-way matching](https://proceedings.iclr.cc/paper_files/paper/2026/hash/1314de02ac3a56579e479737773931d6-Abstract-Conference.html) and [conditional switched loss](https://www.jmlr.org/papers/v20/18-760.html).

## Reproduce the results

Run from the repository root with Python 3.11 or later. Both commands work offline with the standard library.

```sh
python3 reproduce.py
python3 -m unittest discover -s tests -v
```

The first command checks all 21 tables and three generated figures. [Rebuild the PDFs or export the data](data/README.md#verification). The [release](https://github.com/wcook04/pairwise-accuracy/releases/tag/v1.1.0) includes the model outputs and inference scripts as separate downloads.

| Directory | Contents |
| --- | --- |
| [paper/](paper/) | Short paper, supplement, LaTeX sources, five figures and calculated table values |
| [data/](data/) | Seventeen CSVs, a [data dictionary](data/README.md) and the [experiment design](data/design.json) |
| [analysis/](analysis/) | [Clues](analysis/clues.py), [bets](analysis/bets.py), [scoring](analysis/audit.py), [comparisons](analysis/extensions.py), [figures](analysis/figures.py) and [archive export](analysis/export.py) |
| [tests/](tests/) | Numerical checks, examples, input hashes and release layout |

Will Cook · [Citation](CITATION.cff) · [Apache 2.0](LICENSE) · [Credits](NOTICE) · [Original study](https://github.com/wcook04/chameleon-active-design/tree/v0.1.1)

For corrections, open an issue with the affected row and command or send a pull request with a regression test.
