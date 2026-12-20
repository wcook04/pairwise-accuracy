# What Pairwise Accuracy Misses in a Language Model Intervention

[Read the paper · 9 pages](paper/report.pdf) · [Inspect the data](data/) · [Reproduce the results](#reproduce-the-results)

Qwen3-4B sees sixteen films and three clues, *cowboy, pixar, rescue*. It prefers **Toy Story** to **Finding Nemo**. Its answer is **Titanic**.

We double the contributions of eight attention heads. The model now answers **Toy Story**. A test against Finding Nemo gives both answers full credit.

| On the same 48 prompts | Before | After |
| --- | ---: | ---: |
| Beat the designated rival | 43 | 43 |
| Beat all fifteen rivals | 33 | 38 |
| Got both sides of a pair right | 12/24 | 15/24 |

All five corrections displaced a third name. [See the answers](data/clues.csv) or [compare the sixteen scores](data/scores.csv).

![Seven targets started in second place. None crosses zero against its paired rival. Five cross zero against the strongest competitor.](paper/runner-up.svg)

## Did the model use the clue?

Keep each pair of predictions and score both ways of assigning them to the questions. Their average is what a fair coin would earn.

- **Clues.** Doubling the heads improves the log score by **0.913 nats** per prompt. Assign the predictions at random and it gets **0.623 nats worse**.
- **Bets.** In a separate experiment, deleting one head adds 22 correct bets in 144 decisions. **99.55% of the payout gain survives random assignment.** The model changes its bet eleven times and switches the wrong way ten times. [Check the pairs](data/bets.csv).

These are retrospective comparisons on one checkpoint and authored prompts. They tell us what changed in the answers. The computation inside the heads remains open.

## Reproduce the results

From the repository root, run Python 3.11 or later. The calculation works offline with the standard library.

```sh
python3 reproduce.py
```

It prints the comparisons above and finishes with `All 10 paper tables match.` A mismatch exits with an error. [Run the tests or rebuild the PDF](data/README.md#verification).

| Where to look | Contents |
| --- | --- |
| [Paper](paper/) | PDF, LaTeX source, two figures and the table values |
| [Data](data/) | Eight CSVs, their units and the table each supports |
| [Analysis](analysis/) | [Clues and speakers](analysis/clues.py), [bets](analysis/bets.py) and the [archive export](analysis/export.py) |

Will Cook · [Citation](CITATION.cff) · [Apache 2.0](LICENSE) · [Credits](NOTICE)

The [original study](https://github.com/wcook04/chameleon-active-design/tree/v0.1.1) holds the [technical supplement](https://github.com/wcook04/chameleon-active-design/blob/v0.1.1/paper/annex.pdf), [model reruns](https://github.com/wcook04/chameleon-active-design/blob/v0.1.1/REPRODUCE.md) and [earlier experiments](https://github.com/wcook04/chameleon-active-design/blob/v0.1.1/results/SUMMARY.md). For corrections, open an issue with the affected row and command, or send a pull request with a regression test.
