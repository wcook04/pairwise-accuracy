# From a prediction to a paper table

[Paper](../paper/report.pdf) · [Analysis](../analysis/) · [Run the checks](#verification)

Start with [the Movies row](clues.csv?plain=1#L6). The key is `pair=1, order=early, side=0`. In [the sixteen scores](scores.csv?plain=1#L66-L81), subtract Finding Nemo's score from each film's. Toy Story leads Nemo by 1.000 nat before the edit and 3.125 after. Titanic leads Nemo by 1.375 and 1.500. Toy Story overtakes Titanic.

## What the files contain

| Paper | File | Unit of observation |
| --- | --- | --- |
| Tables 1–3, Figure 1 | [clues.csv](clues.csv) | One prompt per row. The three name columns are greedy replies. The word columns are separate public clue requests, greedy and two fixed seeds. |
| Tables 1–3, 5, Figures 1–2 | [scores.csv](scores.csv) | One of sixteen candidate names per prompt. Each score is a natural log probability of the whole name with leading space and turn end. |
| Table 2, Figure 2 | [controls.csv](controls.csv) | One matched group of eight heads per row. Each roll column gives cue sensitivity averaged over its two orders. Head indices are written as block.head. |
| Tables 4–5 | [letters.csv](letters.csv) | One assignment of letters to cells for a prompt and setting. The sixteen logits are already mapped back into grid order. |
| Table 6 | [speaker.csv](speaker.csv) | One informed speaker draw. Includes blocked proposals, the first ruling and the word shown to players. Blank retries were unused. |
| Tables 7, 10 | [bets.csv](bets.csv) | One decision per row. Two rows share a grid order, table order, reward frame and favourite. Only held-out rows have intervention results. Table 7 works through one example using the stated ticket counts. |
| Table 8 | [readouts.csv](readouts.csv) | One prompt with predictions at five depths. Reader columns apply to switch pairs. The three-name output projection applies to the main prompts. The shown prompts include expected totals. |
| Table 9 | [screen.csv](screen.csv) | One of 224 heads. Mean first-token log odds change and positive count over 144 screening decisions, plus control indices for the three selected heads. |

### Clues

Join on `pair, order, side`. The two sides exchange the target and rival. Early and late tell you where the changing clue appeared. Counts pool prompts. Averages give each of five topics equal weight. The two Countries boards share a topic. A tie for a letter goes to the first cell in grid order for the hit count, or receives fractional credit for the split score. One zeroed greedy reply differs from the highest-scoring name. Both answers are wrong.

The selected heads in block.head notation are `23.26 35.25 21.19 29.6 22.11 29.11 30.5 24.29`. Control groups were scored only on the designated names. The original collection stopped during a separate knockout after all primary settings and controls had been saved. Its final restoration log is missing. [Coverage and exclusions](https://github.com/wcook04/chameleon-active-design/blob/v0.1.1/results/day_run/README.md#what-survived).

### Bets

Use `split=validation` for the intervention results. Compare `top` with `target_1` (delete block 32 head 0), `control_1` (delete head 22 in that block) and `clean_without_fish` (ignore Fish in the original ranking). Joint edits use all three heads. Transfers take their outputs from the same decision with Pizza and Cake rows exchanged. A miss pays either zero or three. The 54-ticket favourite earns four on a hit, the 18-ticket alternative seven, and each of fourteen two-ticket items four. All payouts are expectations per bet.

## Verification

From the repository root, run

```sh
python3 reproduce.py
python3 -m unittest discover -s tests -v
```

The first command recalculates nine sets of table rows and compares them with [the published values](../paper/evidence.tex). It checks the worked payout table directly in the [LaTeX source](../paper/report.tex). It reads saved predictions and head summaries. Training the readers, rescoring the model and regenerating the SVGs use the [experiment archive](https://github.com/wcook04/chameleon-active-design/blob/v0.1.1/REPRODUCE.md).

To typeset a local copy, install Tectonic and the system Cairo library, then run

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install CairoSVG==2.9.0
python reproduce.py --pdf
```

This writes `build/report.pdf` and leaves the published copy intact. Tectonic can fetch TeX resources on first use. With Homebrew Cairo on macOS, set `export DYLD_FALLBACK_LIBRARY_PATH="$(brew --prefix)/lib"` if loading Cairo fails.

## Source of the measurements

The inputs come from [the original release at 09961dc](https://github.com/wcook04/chameleon-active-design/tree/09961dcfd4f6ff22b923e0aefd3ebdb2766787aa). The short paper, its LaTeX source and both SVGs are unchanged. [Clue records](https://github.com/wcook04/chameleon-active-design/tree/v0.1.1/results/day_run/records/part_a) supply the first four CSVs. [Speaker and betting records](https://github.com/wcook04/chameleon-active-design/tree/v0.1.1/results/data) supply the other four. The betting decision CSV is copied verbatim. The remaining files retain the columns used here.

To check the extraction itself, run the following in a virtual environment from the repository root. The first command downloads the source archive into a new directory under `build/`. This route needs NumPy and Git.

```sh
git clone --depth 1 --branch v0.1.1 https://github.com/wcook04/chameleon-active-design.git build/archive
python -m pip install ./build/archive
python3 analysis/export.py build/archive build/export
for file in data/*.csv; do cmp "$file" "build/export/${file##*/}" || exit 1; done
```

The export runs the archive's own Python analysis. The normal reproduction command has no dependency on the archive.
