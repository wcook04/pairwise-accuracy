"""Optional provenance check. Recreate the CSVs from the published experiment archive."""

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import mean

REVISION = "09961dcfd4f6ff22b923e0aefd3ebdb2766787aa"
ARMS = {"unedited": "clean", "doubled": "top_xor_2x", "zeroed": "top_xor_0x"}


def save(out, name, header, rows):
    with (out / name).open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split() if isinstance(header, str) else header)
        writer.writerows(rows)


def clues(out, day):
    day.analyze(day.DEFAULT)  # verify original checksums, joins and selection
    base = day.DEFAULT / "records/part_a"
    cases, scores, letters, controls = [], [], [], []
    for i in range(12):
        runs = {
            key: json.loads((base / folder / f"pair_{i:02}.json").read_bytes())["payload"]
            for key, folder in ARMS.items()
        }
        for side in range(2):
            for order in ("early", "late"):
                key = [i, order, side]
                h = {k: r["histories"][f"side{side}_{order}"] for k, r in runs.items()}
                first = h["unedited"]
                names = [r["direct"]["greedy"]["raw_text"].strip() for r in h.values()]
                words = [
                    h[k]["clues_gen"][mode]["raw_text"].strip()
                    for k in ("unedited", "doubled")
                    for mode in ("greedy", "seed_1701", "seed_2903")
                ]
                cases.append(
                    [
                        *key,
                        runs["unedited"]["family"],
                        ", ".join(first["clues"]),
                        first["intended_item"],
                        runs["unedited"]["items"][1 - side],
                        *names,
                        *words,
                    ]
                )
                cells = list(first["remapped"]["maps"][0]["logits_by_cell"])
                for cell, item in zip(cells, first["direct"]["raw_log_p_16"], strict=True):
                    if item == first["intended_item"] and cell != first["intended_cell"]:
                        raise ValueError("Inconsistent cell order")
                    scores.append(
                        [*key, cell, item, *(r["direct"]["raw_log_p_16"][item] for r in h.values())]
                    )
                for arm, r in h.items():
                    for j, m in enumerate(r["remapped"]["maps"]):
                        letters.append([*key, arm, j, *(m["logits_by_cell"][c] for c in cells)])
    for file in sorted((base / "boost_controls_19").glob("ctrl_*.json")):
        c = json.loads(file.read_bytes())["payload"]
        heads = " ".join(f"{i}.{j}" for i, j in c["heads"])
        controls.append([c["seed"], heads, *(r["D_mean"] for r in c["pairs"])])
    save(
        out,
        "clues.csv",
        "pair order side topic clues target rival unedited doubled zeroed "
        "word word_1701 word_2903 doubled_word doubled_1701 doubled_2903",
        cases,
    )
    save(out, "scores.csv", "pair order side cell name unedited doubled zeroed", scores)
    save(out, "letters.csv", "pair order side setting map " + " ".join(cells), letters)
    save(out, "controls.csv", "seed heads " + " ".join(f"roll{i}" for i in range(12)), controls)


def speaker(out, sp):
    data = json.loads(sp.ARCHIVE.read_bytes())
    sp.audit(data)
    study = data[sp.PILOTS[1]]
    rows = []
    for case, record in zip(study["plan"]["cases"], study["records"], strict=True):
        topic, context, arm = case["label"].split("-")
        events = iter(record["events"])
        for j, review in enumerate(record["review"]):
            attempts = []
            for _ in review["checks"]:
                p = next(events)["record"]
                attempts.append(sp.display(p["raw"], p["capped"])["word"])
            rows.append(
                [
                    topic,
                    context,
                    arm,
                    j,
                    case["secret"],
                    case["previous"],
                    *attempts,
                    *([""] * (3 - len(attempts))),
                    review["checks"][0],
                    review["shown"],
                ]
            )
    save(
        out,
        "speaker.csv",
        "topic context setting draw secret opening first retry1 retry2 ruling shown",
        rows,
    )


def bet_scores(out, food, held, archived):
    names = [form for form in food.FORMS if not form.startswith(" ")]
    arms = ("clean", "target_1", "control_1", "target_joint", "control_joint")
    fields = ("grid", "table", "frame", "favourite", "wrong_pay")
    expected = {
        (int(r["grid"]), int(r["table"]), r["frame"], r["favourite"], int(r["wrong_pay"])): r
        for r in csv.DictReader(archived.splitlines())
        if r["split"] == "validation"
    }
    decisions = {}
    for record in held:
        r = record["key"]
        if not food.heads.diagnostic(r):
            continue
        key = (r["grid"], r["table"], r["frame"], r["favourite"], 3 if r["contract"] == "bonus" else 0)
        if key in decisions:
            raise ValueError(f"Duplicate validation decision: {key}")
        decisions[key] = record["arms"]
    if len(expected) != 144 or decisions.keys() != expected.keys():
        raise ValueError("Validation score coverage differs from the archive")

    rows = []
    for key, results in sorted(decisions.items()):
        for arm in arms:
            logp = results[arm]["logp"]
            top = max(names, key=logp.__getitem__)
            column = "top" if arm == "clean" else arm
            if top != expected[key][column]:
                raise ValueError(f"Validation score winner differs for {key}, {arm}")
            rows.append([*key, arm, *(f"{logp[name]:.12g}" for name in names)])
    save(out, "bet_scores.csv", [*fields, "arm", *names], rows)


def bets(out, food):
    source = food.DATA
    rows, scores, _ = food.baseline(food.tc.load(source / food.BASE))
    food.readers(rows, food.tc.load(source / food.READERS))
    patches = food.tc.load(source / food.PATCHES)
    selection, _, held = food.interventions(rows, scores, patches)
    # Clean, then blocks 29 to 35 in head order. Scores start with Pizza, Cake.
    from analysis.bets import CAKE_SHIFT

    screen = patches["discovery"]
    i = 1 + (32 - 29) * 32
    shift = mean((z[i][1] - z[i][0]) - (z[0][1] - z[0][0]) for _, _, _, z in screen)
    if len(screen) != 144 or abs(shift - CAKE_SHIFT) > 1e-12:
        raise ValueError("Incorrect discovery shift for the Food reranking check")
    archived = (source / food.CSV).read_text(encoding="utf-8")
    if food.pairs(rows, held) != archived:
        raise ValueError("Archived bets differ")
    shutil.copyfile(source / food.CSV, out / "bets.csv")
    bet_scores(out, food, held, archived)

    probes = []
    for r in rows:
        switch = food.a.conflict(r) and r["contract"] in ("bonus", "both")
        if r["tag"] != "main" and not switch:
            continue
        decoders, projections = [], []
        for block in map(str, food.a.DEPTHS):
            v = r["decoder"][block]
            decoders.append(("Pizza" if v > 0 else "Cake" if v < 0 else "tie") if switch else "")
            if r["tag"] == "main":
                z = r["projected_logits"][block]
                projections.append(food.heads.TARGETS[z.index(max(z))] if z.count(max(z)) == 1 else "tie")
            else:
                projections.append("")
        probes.append(
            [
                r["grid"],
                r["table"],
                r["frame"],
                r["favourite"],
                r["contract"],
                r["tag"],
                int(switch),
                r["winner"],
                r["top"],
                *decoders,
                *projections,
            ]
        )
    save(
        out,
        "readouts.csv",
        "grid table frame favourite contract task switch optimal top "
        "reader20 reader24 reader28 reader32 reader35 top20 top24 top28 top32 top35",
        probes,
    )
    controls = {tuple(h): k[1] for h, k in zip(selection["selected"], selection["controls"], strict=True)}
    save(
        out,
        "screen.csv",
        "block head mean_change positive matched_head",
        [
            [*r["head"], r["mean"], r["positive"], controls.get(tuple(r["head"]), "")]
            for r in selection["rank"]
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Clean chameleon-active-design v0.1.1 checkout")
    parser.add_argument("out", type=Path, help="New directory for the exported files")
    args = parser.parse_args()
    root = args.archive.resolve()

    def git(*flags):
        return subprocess.check_output(["git", *flags], cwd=root, text=True).strip()

    if git("rev-parse", "HEAD") != REVISION or git("status", "--porcelain"):
        parser.error("Use an unmodified v0.1.1 archive")
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(root), str(root / "src")]
    from scripts.last_word import day_results, food_replay, speaker_replay

    args.out.mkdir(parents=True)
    clues(args.out, day_results)
    bets(args.out, food_replay)
    speaker(args.out, speaker_replay)
