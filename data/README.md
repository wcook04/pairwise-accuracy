# From a prediction to a paper table

[Paper](../paper/report.pdf) · [Analysis](../analysis/) · [Run the checks](#verification)

Start with [the Movies row](clues.csv?plain=1#L6). The key is `pair=1, order=early, side=0`. In [the sixteen scores](scores.csv?plain=1#L66-L81), subtract Finding Nemo's score from each film's. Toy Story leads Nemo by 1.000 nat before the edit and 3.125 after. Titanic leads Nemo by 1.375 and 1.500. Toy Story overtakes Titanic.

The [main paper](../paper/report.pdf) has tables 1–5. The [supplement](../paper/supplement.pdf) has tables S1–S18. Head indices start at zero. For example, `32.0` means layer 32, head 0. [design.json](design.json) records the model revisions, board definitions, selected heads, controls, measurements and file hashes.

The [seven main figures](../analysis/figures.py) use the same rows as the tables. Figure 1 shows the probability of Toy Story after normalizing all sixteen scores. Its bottom panel aligns the two decisions on all 48 prompts, grouped by pairwise outcome and top-1 correctness before and after doubling. Figure 2 holds the predictions fixed and swaps only the scoring targets. Figure 3 uses single-head ablations, amplification and activation patches in [mechanisms_scores.csv](mechanisms_scores.csv).

Figures 4 and 5 compare each model's selected group with 19 controls. In Figure 4, filled signs mark a change in top-1 correctness with no change in the pairwise result. To reproduce panel (c), select pair 2 in [ood_clues.csv](ood_clues.csv), order `late`, on both sides. In [ood_scores_4b.csv](ood_scores_4b.csv), subtract the rival's log score from the target's and find the maximum across all sixteen names in each condition. The margins rise from 3.375 to 5.000 and from 0.625 to 1.750 nats. Pluto becomes the most likely answer on both prompts.

**Figure 5 compares 20 interventions on the same 96 prompts.** The horizontal axis orders groups by their mean pairwise margin after [temperature scaling](../analysis/audit.py). Each point’s height gives the number of correct first choices. The dashed line shows the unedited model, which is excluded from the ranking. Section S5 and Table S6 report the change in mean rank attributable to matching predictions to their prompts.

For panel (c), [compare_interventions](../analysis/extensions.py) sorts the selected group and 19 controls by unrounded scaled margin. Each group is compared with every group to its right. This gives 19 comparisons involving the selected group and 171 between controls. All margins are distinct. The group with the larger margin has more, fewer or equally many correct answers in 129, 47 and 14 comparisons in 4B and 148, 25 and 17 in 1.7B. These counts describe the tested groups, which can share heads. All groups use the same prompts. The [figure tests](../tests/test_paper.py) also compute the counts from the signs of the two score differences.

Figure 6 follows one held-out [bet pair](bets.csv) with grid 1, table 1, points and Pizza as favourite. For each bet, multiply its prize by its ticket share and add the miss payment times the remaining share. Average the two payouts in each row of panel (a). The matrix in (b) counts all 72 pairs by the combination of outcomes before and after ablation. The top left cell counts 52 pairs that repeat a bet under both rules in each run. The bet itself can change between runs, as it does for Fish and Pizza. Shading follows the square root of the count.

Figure 7 uses [decision_comparisons and assignment_totals](../analysis/extensions.py). For each pair, add the scores of the two fixed choices in the observed order and then in the opposite order. Take the maximum within each pair before summing for the best case. Take the minimum instead for the worst case. For payout, divide the summed hundredths by 14,400 to obtain the expected amount per bet. [The tests](../tests/test_paper.py) check the three held-out layouts separately and distinguish this bound from pooling by favourite.

In the supplement, Figure S2 uses the same activation replacements as Figure 3 to decompose the interaction between early and late heads. Figure S3 counts distractor choices in [the four-board betting experiment](multiboard_bets.csv). Figure S1 and the [five corrections](../paper/runner-up.svg) come from the original study. Figure S4 fits inverse temperatures on the other topics separately for each condition. Panel (c) excludes a board from both fitting and evaluation. Table S17 compares alternative fits. Table S18 repeats the omission analysis for all 20 eight-head groups, scoring each retained board with temperatures fitted on the other four.

## Reading the measurements

Within each clue dataset, join on `pair, order, side`. A pair number identifies a roll. Each roll has two orders, and each order has two sides. The answers swap roles across sides. In the long score files, include `name` in the key. Each intervention column gives the log probability of the whole answer, including a leading space and turn end. Normalize over the sixteen candidates before computing log loss. For letters, compare logits within the same map.

A **pairwise win** puts the target ahead of its paired rival. A **top-1 hit** puts it first among all sixteen names. The paper's **D** averages the two target-over-rival log odds in a pair. Its value is twice the log-loss advantage of the actual assignment over a fair reassignment. We average losses and margins within topics, then weight topics equally. Counts pool individual prompts. The two Countries grids in the original evaluation form one topic.

For top-1 decisions, the swapped count is the number of times the rival comes first. Random assignment gives the average of that count and the actual hits. Subtract the random expectation from the actual count to obtain the matching benefit. This calculation uses the archived scores for the original clues. The separate rerun changes one unedited rival count (Section S1).

The exploratory [Food reranking check](../analysis/bets.py) masks Fish and adds 0.3532986111 to Cake's original sequence score. The [exporter](../analysis/export.py) verifies the offset from the 144 original discovery rows in [rescue_heads.json](https://github.com/wcook04/chameleon-active-design/blob/v0.1.1/results/data/rescue_heads.json). It is the mean change in the Cake minus Pizza first-token logit difference when ablating head 32.0. The mask-only comparison uses offset zero. Both predictions are compared with the ablated distributions and choices in [bet_scores.csv](bet_scores.csv).

### Original predictions and bets

The first eight CSVs are unchanged from [v1.0.0](https://github.com/wcook04/pairwise-accuracy/tree/v1.0.0/data). The ninth adds the sixteen bare-name scores for five conditions on the 144 held-out Food decisions from the same [experiment archive](https://github.com/wcook04/chameleon-active-design/tree/v0.1.1).

| File | Each row contains | Tables |
| --- | --- | --- |
| [clues.csv](clues.csv) | One of 48 clue histories, greedy private answers and separate public clue requests under greedy decoding and two seeds | 1–3, S1–S2 |
| [scores.csv](scores.csv) | One candidate per history, scored with the selected heads unchanged, doubled or zeroed | 1–3, S1–S2, S5–S6, S16 |
| [controls.csv](controls.csv) | One of 19 matched head groups and its two-name margin per roll, averaged over orders | S1 |
| [letters.csv](letters.csv) | One history, setting and letter assignment. Logits are mapped back to grid cells | 2–3, S4–S6 |
| [speaker.csv](speaker.csv) | An informed speaker's proposals, ruling and final clue. Unused retries are blank | S11 |
| [bets.csv](bets.csv) | One Food decision, payoffs and choices. Intervention columns are populated for the 144 validation decisions | 4–5 |
| [readouts.csv](readouts.csv) | A Food prompt and readouts from five layers. The linear reader and output projection use different subsets | S12 |
| [screen.csv](screen.csv) | One of 224 heads screened on 144 discovery decisions, with matched indices for the selected three | S13 |
| [bet_scores.csv](bet_scores.csv) | One validation decision and intervention, with scores for all sixteen bare names | S6, S16 |

For the Food example, group the validation rows by `grid, table, frame, favourite`. The two values of `wrong_pay` are 0 and 3. Compare the unedited choice (`top`) with `target_1` (zero head 32.0), `control_1` (zero 32.22) or `clean_without_fish` (remove Fish from the ranking). The [payout calculation](../analysis/bets.py) works in hundredths.

### Additional experiments

The original clue environment used PyTorch 2.15. The archived Food screen and patches used MLX. The additional experiments used PyTorch 2.8.0 and Transformers 4.57.6 with bfloat16 on Apple MPS. Compare each change with the unedited scores from the same run. The 4B repeat of the original prompts in `controls_16way.csv` supplies that baseline for the activation experiments.

| File | Each row contains | Tables |
| --- | --- | --- |
| [controls_16way.csv](controls_16way.csv) | One of sixteen names per original prompt, scored under the selected group, 19 matched groups and additional controls | 2–3, S3, S6, S9–S10 |
| [mechanisms_scores.csv](mechanisms_scores.csv) | One candidate per original prompt across single-head edits, early and late groups, addition and replacement of activations | 3, S9–S10 |
| [head_anatomy.csv](head_anatomy.csv) | Head readouts, speaker probabilities or a betting probe, as defined below | S10, S14 |
| [ood_clues.csv](ood_clues.csv) | One of 96 prompts on six new boards. The file names use `ood` for this evaluation | 2–3, S6–S8, S17–S18 |
| [ood_scores_4b.csv](ood_scores_4b.csv) | A candidate on one new prompt across the 4B conditions | 2–3, S6–S8, S17–S18 |
| [ood_scores_17b.csv](ood_scores_17b.csv) | The corresponding candidate and prompt for 1.7B, with that model's own heads and controls | 2–3, S6–S8, S17–S18 |
| [qwen17b_discovery.csv](qwen17b_discovery.csv) | A selected clue head and change in D, the selected betting head and screening margin change, or first-token projections for three names | Section S1, Table S15 |
| [multiboard_bets.csv](multiboard_bets.csv) | One model, format, card, layout, favourite, rule and intervention. Scores start with `s_A, s_D, s_B` (D is the distractor), then the other names in board order. The three-option format leaves those thirteen cells blank | S14–S15 |

The two betting score files use natural log probabilities of complete names without a leading space, including turn end. In `multiboard_bets.csv` group by `model, mode, card, grid, table, favourite, arm` to compare the two values of `wrong_pay`.

In `head_anatomy.csv`, the meaning of each column depends on `kind`. Direct logit attribution (DLA) projects a head's contribution onto a token while holding the final normalization scale fixed. It differs from the effect of deleting the head.

| Kind | Values in column order | Attention columns |
| --- | --- | --- |
| `clue_head` | Mean first-token DLA for target, rival, target minus rival and the highest-scoring other name across 48 histories. The speaker columns give secret-token DLA and attention over 12 contexts | Target, rival, changed clue, fixed clues, all grid items |
| `speaker_arm` | Mean probability of a secret's initial token across variants, mean log probability of the first token of the space-prefixed secret and count of top tokens matching a secret word | Unused |
| `bet_L32H0` | DLA for A, D and B on one layout at zero miss payout. For example, D gets +7.248 on Food and +0.046 on Elements in `ADB_ADB` | D on the grid and in the payout table. The note lists the three most attended tokens |

**Two corrections before release.** The preliminary 4B attribution calculation used the residual after final normalization to set its scale. We reran 92 probe prompts using the residual entering that normalization. The preliminary `11_clamp_L_to_01` column also used a fully unedited donor. We replaced all 768 scores using a donor with ordinary early gain and doubled late gain, capturing the late vectors before their local gain. The recipient doubles both groups. The measurements download includes `corrections.json` with hashes, checks and the fields replaced.

## Verification

Run these commands at the repository root with Python 3.11 or later. They require only the standard library.

```sh
python3 reproduce.py
python3 -m unittest discover -s tests -v
```

The first command compares the regenerated [table values](../paper/evidence.tex) and ten SVGs with the published copies. It checks the worked ticket example directly in [report.tex](../paper/report.tex), covering 23 tables in total. The tests check the release layout and hashes, including both original figures. In a Git clone, `python3 tests/test_layout.py --index` checks the staged files.

To build both PDFs, install Tectonic, Cairo and CairoSVG. The first Tectonic run may download TeX resources.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install CairoSVG==2.9.0
python reproduce.py --pdf
```

This writes `build/report.pdf` and `build/supplement.pdf`. On macOS, if Cairo is installed by Homebrew and Python cannot find it, run `export DYLD_FALLBACK_LIBRARY_PATH="$(brew --prefix)/lib"` first.

## Regenerating the CSVs

Start with a fresh `build/archive` and export directories. In a Python 3.12 virtual environment, clone the pinned original experiments and recreate the first nine files.

```sh
git clone --depth 1 --branch v0.1.1 https://github.com/wcook04/chameleon-active-design.git build/archive
python -m pip install ./build/archive
python analysis/export.py build/archive build/export
for file in build/export/*.csv; do cmp "$file" "data/$(basename "$file")" || exit 1; done
```

Download the [protocol](https://github.com/wcook04/pairwise-accuracy/releases/download/v1.9.0/pairwise-accuracy-protocol.zip) and [measurements](https://github.com/wcook04/pairwise-accuracy/releases/download/v1.9.0/pairwise-accuracy-measurements.zip) into `build/`. The second export recovers eight additional CSVs and independently exports `bet_scores.csv` from the same archive. No model weights are needed.

```sh
unzip -q build/pairwise-accuracy-protocol.zip -d build
unzip -q build/pairwise-accuracy-measurements.zip -d build
cmp data/design.json build/pairwise-accuracy-protocol/design.json
python build/pairwise-accuracy-protocol/run.py --archive build/archive export \
  --results build/measurements --archived-bets data/bets.csv --output build/extension
for file in build/extension/*.csv; do cmp "$file" "data/$(basename "$file")" || exit 1; done
```

For new inference, use the README inside the protocol ZIP and its pinned environment. The runner requires Apple Silicon with MPS. Different hardware and library versions can change individual scores. The [earlier study](https://github.com/wcook04/chameleon-active-design/blob/v0.1.1/REPRODUCE.md) documents the original runs separately.
