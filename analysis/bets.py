"""Rescore fixed choices under both rules, in hundredths of a unit."""

from . import paired, read, table

KEYS = ("grid", "table", "frame", "favourite")
RULES = {
    "top": "Unedited",
    "target_1": "Ablate 32.0",
    "control_1": "Ablate 32.22",
    "target_joint": "Ablate selected three",
    "control_joint": "Ablate three controls",
    "target_transfer": "Patch selected three",
    "control_transfer": "Patch three controls",
    "clean_without_fish": "Ignore Fish",
    "favourite": "Most tickets",
}


def payout(favourite, name, miss):
    """All fourteen low-ticket names have the same odds and prize as Fish."""
    if not name:
        raise ValueError("Missing decision")
    if name == favourite:
        tickets, prize = 54, 4
    elif name in ("Pizza", "Cake"):
        tickets, prize = 18, 7
    else:
        tickets, prize = 2, 4
    return tickets * prize + (100 - tickets) * miss


def validation():
    rows = [r for r in read("bets", 288) if r["split"] == "validation"]
    pairs = paired(rows, KEYS, "wrong_pay", ("0", "3"))
    if len(pairs) != 72 or {a["grid"] for a, b in pairs} != {"1", "2", "5"}:
        raise ValueError("Wrong held-out grid coverage")
    for a, b in pairs:
        for r in (a, b):
            values = {n: payout(r["favourite"], n, int(r["wrong_pay"])) for n in ("Pizza", "Cake", "Fish")}
            if r["optimal"] != max(values, key=values.get) or any(
                r[n] != f"{v / 100:.2f}" for n, v in values.items()
            ):
                raise ValueError("Inconsistent prize table")
    return pairs


def returns(pairs, rule):
    value = reverse = both = neither = fish = hits = switches = backwards = 0
    for (a, b), (actual, swapped) in zip(pairs, pair_payouts(pairs, rule), strict=True):
        x, y = a[rule], b[rule]
        right = (x == a["optimal"]) + (y == b["optimal"])
        hits += right
        both += right == 2
        neither += right == 0
        switches += x != y
        backwards += actual < swapped
        fish += (x == "Fish") + (y == "Fish")
        value += actual
        reverse += swapped
    return {
        "hits": hits,
        "both": both,
        "neither": neither,
        "fish": fish,
        "switches": switches,
        "backwards": backwards,
        "value": value,
        "reverse": reverse,
        "random": (value + reverse) / 2,
    }


def readers():
    rows = read("readouts", 1440)
    main = [r for r in rows if r["task"] == "main"]
    fish = [r for r in main if r["top"] == "Fish"]

    def switches(task):
        cases = [r for r in rows if r["task"] == task and r["switch"] == "1"]
        return paired(cases, KEYS, "contract", ("both", "bonus"))

    bets, printed = switches("main"), switches("shown")
    twice = [(a, b) for a, b in bets if a["top"] == b["top"] == "Fish"]
    if (len(main), len(fish), len(bets), len(printed), len(twice)) != (1152, 337, 144, 144, 36):
        raise ValueError("Incomplete readout data")
    for block in ("20", "24", "28", "32", "35"):

        def correct(r, column="reader" + block):
            return r[column] == r["optimal"]

        yield [
            block,
            sum(correct(r) for pair in bets for r in pair),
            *(sum(correct(a) and correct(b) for a, b in group) for group in (bets, twice, printed)),
            sum(r["top" + block] == r["optimal"] for r in fish),
        ]


def results():
    pairs = validation()
    scale = 2 * len(pairs) * 100
    edits = []
    for rule, name in RULES.items():
        r = returns(pairs, rule)
        edits.append(
            [
                name,
                r["hits"],
                r["both"],
                r["neither"],
                r["fish"],
                f"{r['value'] / scale:.5f}",
                f"{r['random'] / scale:.5f}",
                f"{(r['value'] - r['reverse']) / scale:+.5f}",
            ]
        )
    ranked = sorted(read("screen", 224), key=lambda r: -float(r["mean_change"]))
    top = [
        [
            r["block"],
            r["head"],
            f"{float(r['mean_change']):+.3f}",
            r["positive"],
            r["block"],
            r["matched_head"],
        ]
        for r in ranked[:3]
    ]
    return {"FoodEdits": table(edits), "FoodReaders": table(readers()), "FoodScreen": table(top)}


def pair_payouts(pairs, arm):
    """Matched and swapped totals for each presentation, in hundredths."""
    for a, b in pairs:
        if a["wrong_pay"] != "0" or b["wrong_pay"] != "3" or any(a[k] != b[k] for k in KEYS):
            raise ValueError("Expected the two rules for the same presentation")
        favourite = a["favourite"]
        x, y = a[arm], b[arm]
        yield (
            payout(favourite, x, 0) + payout(favourite, y, 3),
            payout(favourite, y, 0) + payout(favourite, x, 3),
        )


def pooled_ceiling(pairs, arm):
    """Relax exact matching. Pool bets with the same favourite across presentations."""
    total = 0
    for fav in ("Pizza", "Cake"):
        choices = [r[arm] for p in pairs for r in p if r["favourite"] == fav]
        changes = sorted((payout(fav, x, 0) - payout(fav, x, 3) for x in choices), reverse=True)
        total += sum(payout(fav, x, 3) for x in choices) + sum(changes[: len(choices) // 2])
    return total


# Mean first-token log-odds shift on the discovery split, verified by export.py.
CAKE_SHIFT = 0.3532986111111111


def reranking(shift):
    """Approximate edited distributions with one fixed offset and Fish excluded."""
    from statistics import mean

    from .audit import softmax

    rows = [r for r in read("bet_scores", 720) if r["arm"] in ("clean", "target_1")]
    keys = (*KEYS, "wrong_pay")
    names = [k for k in rows[0] if k not in (*keys, "arm")]
    if len(names) != 16:
        raise ValueError("Expected 16 bet scores")
    distances = []
    agreements = 0
    for before, after in paired(rows, keys, "arm", ("clean", "target_1")):
        z = [float(before[n]) for n in names]
        z[names.index("Fish")] = float("-inf")
        z[names.index("Cake")] += shift
        edited = [float(after[n]) for n in names]
        agreements += z.index(max(z)) == edited.index(max(edited))
        distances.append(sum(abs(p - q) for p, q in zip(softmax(z), softmax(edited), strict=True)) / 2)
    return agreements, mean(distances)
