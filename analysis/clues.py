"""Score the original name and letter tasks. Each pair fixes the roll, clue order and optional letter map."""

from collections import Counter, defaultdict
from itertools import combinations
from math import exp, fsum, log, log1p
from statistics import mean

from . import paired, read, table

SETTINGS = ("zeroed", "unedited", "doubled")
TOPICS = ("food", "movies", "countries", "fairy_tales", "musicals")
CELLS = [f"{c}{n}" for n in range(1, 5) for c in "ABCD"]


def macro(rows, field, omit=None):
    """Weight each topic equally, including Countries with its two grids."""
    return mean(mean(r[field] for r in rows if r["topic"] == t) for t in TOPICS if t != omit)


def score(case, logits, layout):
    target, rival = case["target"], case["rival"]
    if len(logits) != 16 or len({target, rival} & logits.keys()) != 2:
        raise ValueError("Expected sixteen distinct names including both targets")
    best = max(logits.values())
    top = max(logits, key=logits.get)
    ties = [k for k, v in logits.items() if best - v <= 1e-9]
    weights = [exp(x - best) for x in logits.values()]
    normalizer = fsum(weights)
    margin = logits[target] - logits[rival]
    loss = best - logits[target] + log(normalizer)
    inside = log1p(exp(-margin))
    return dict(
        case,
        layout=layout,
        top=top,
        rank=1 + sum(z > logits[target] for z in logits.values()),
        hit=top == target,
        win=margin > 0,
        margin=margin,
        loss=loss,
        outside=loss - inside,
        inside=inside,
        ties=len(ties) > 1,
        credit=(target in ties) / len(ties),
        p=[w / normalizer for w in weights],
    )


def tv(a, b):
    return fsum(abs(x - y) for x, y in zip(a["p"], b["p"], strict=True)) / 2


def evaluate(rows):
    pairs = paired(rows, ("pair", "order", "layout"), "side", ("0", "1"))
    for a, b in pairs:
        if (a["target"], a["rival"], a["topic"]) != (b["rival"], b["target"], b["topic"]):
            raise ValueError("Targets must exchange within a pair")
        d = (a["margin"] + b["margin"]) / 2
        equal = log1p(exp(-d))
        for r in (a, b):
            r["equal"] = equal
            r["imbalance"] = (a["inside"] + b["inside"]) / 2 - equal
            r["cue_tv"] = tv(a, b)
    counts = Counter(int(a["hit"]) + int(b["hit"]) for a, b in pairs)
    return dict(
        hits=sum(r["hit"] for r in rows),
        wins=sum(r["win"] for r in rows),
        both_wins=sum(a["win"] and b["win"] for a, b in pairs),
        both=counts[2],
        one=counts[1],
        neither=counts[0],
        **{k: macro(rows, k) for k in ("margin", "outside", "equal", "imbalance", "loss")},
    )


def key(r):
    return r["pair"], r["order"], r["side"]


def histories():
    cases = read("clues", 48)
    boards, maps = defaultdict(dict), defaultdict(dict)
    for r in read("scores", 768):
        boards[key(r)][r["cell"]] = r
    for r in read("letters", 576):
        maps[key(r), r["setting"]][int(r["map"])] = r
    names, letters = {}, {}
    for arm in SETTINGS:
        direct, tags = [], []
        for case in cases:
            board = boards[key(case)]
            z = {board[c]["name"]: float(board[c][arm]) for c in CELLS}
            result = score(case, z, 0)
            direct.append(result)
            layouts = []
            for i in range(4):
                m = maps[key(case), arm][i]
                layouts.append(score(case, {board[c]["name"]: float(m[c]) for c in CELLS}, i))
            comparisons = list(combinations(layouts, 2))
            result["agreement"] = sum(a["top"] == b["top"] for a, b in comparisons)
            result["map_tv"] = mean(tv(a, b) for a, b in comparisons)
            tags.extend(layouts)
        names[arm], letters[arm] = direct, tags
    return names, letters


def speaker():
    draws = read("speaker", 96)
    groups = {
        "clean": "Unedited",
        "double": "Selected heads doubled",
        "control_53001": "Matched group A doubled",
        "control_53002": "Matched group B doubled",
    }
    for arm, label in groups.items():
        rows = [r for r in draws if r["setting"] == arm]
        secret = sum(r["first"].casefold() in r["secret"].casefold().split() for r in rows)
        yield (
            label,
            secret,
            sum(r["ruling"] == "board" for r in rows) - secret,
            sum(r["shown"] == "[pass]" for r in rows),
        )


def results():
    names, letters = histories()
    direct, tags, costs = [], [], []
    for arm in SETTINGS:
        rows, mapped = names[arm], letters[arm]
        n, m = evaluate(rows), evaluate(mapped)
        random_loss = n["loss"] + n["margin"] / 2
        direct.append(
            [
                arm.title(),
                f"{n['margin']:.3f}",
                f"{n['wins']}/48",
                f"{n['both_wins']}/24",
                f"{n['hits']}/48",
                n["both"],
                n["one"],
                n["neither"],
                f"{n['loss']:.3f}",
                f"{random_loss:.3f}",
            ]
        )
        tags.append(
            [
                arm.title(),
                f"{m['hits']}/192",
                f"{macro(mapped, 'credit'):.1%}",
                sum(r["ties"] for r in mapped),
                f"{m['loss']:.3f}",
                f"{sum(r['agreement'] for r in rows)}/288",
                f"{macro(rows, 'map_tv'):.3f}",
                f"{macro(mapped, 'cue_tv'):.3f}",
            ]
        )
    for label, data in (("Names", names), ("Letters", letters)):
        fields = ("margin", "outside", "equal", "imbalance", "loss")
        costs.append(
            [
                label,
                *(f"{macro(data['doubled'], k) - macro(data['unedited'], k):+.3f}" for k in fields),
            ]
        )

    before, after = names["unedited"], names["doubled"]
    moves = []
    for a, b in zip(before, after, strict=True):
        if a["top"] != b["top"]:
            new = r"\textbf{%s}" % b["top"] if b["hit"] else b["top"]
            moves.append([a["clues"], a["target"], a["top"], new, f"{a['rank']} to {b['rank']}"])

    controls = [
        [dict(topic=r["topic"], margin=float(ctrl["roll" + r["pair"]])) for r in before]
        for ctrl in read("controls", 19)
    ]
    base = macro(before, "margin")
    changes = [macro(c, "margin") - base for c in controls]
    families = []
    for topic in TOPICS:
        a, b = ([r for r in batch if r["topic"] == topic] for batch in (before, after))
        reduced = macro(after, "margin", topic)
        rank = 1 + sum(macro(c, "margin", topic) >= reduced for c in controls)
        families.append(
            [
                topic.replace("_", " ").title(),
                len(a),
                sum(r["hit"] for r in a),
                sum(r["hit"] for r in b),
                *(
                    f"{mean(r[k] for r in b) - mean(r[k] for r in a):+.2f}"
                    for k in ("margin", "loss")
                ),
                f"{reduced - macro(before, 'margin', topic):+.2f}",
                rank,
            ]
        )
    return dict(
        DayScores=table(direct),
        DayTags=table(tags),
        DayFamilies=table(families),
        DayMoves=table(moves),
        DayDeltaLoss=table(costs),
        DayEffect=f"{macro(after, 'margin') - base:+.3f}",
        DayMaxControl=f"{max(changes):+.3f}",
        DayMinControl=f"{min(changes):+.3f}",
        SpeakerRows=table(speaker()),
    )
