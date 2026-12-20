"""Tables 7–10. Rescore fixed choices under both rules, in hundredths of a unit."""

from . import paired, read, table

KEYS = ("grid", "table", "frame", "favourite")
RULES = {
    "top": "Unedited",
    "target_1": "Delete L32 H0",
    "control_1": "Delete L32 H22",
    "target_joint": "Delete selected",
    "control_joint": "Delete control",
    "target_transfer": "Transfer selected",
    "control_transfer": "Transfer control",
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
            values = {
                n: payout(r["favourite"], n, int(r["wrong_pay"])) for n in ("Pizza", "Cake", "Fish")
            }
            if r["optimal"] != max(values, key=values.get) or any(
                r[n] != f"{v / 100:.2f}" for n, v in values.items()
            ):
                raise ValueError("Inconsistent prize table")
    return pairs


def returns(pairs, rule):
    value = reverse = both = neither = fish = hits = switches = backwards = 0
    for a, b in pairs:
        x, y = a[rule], b[rule]
        favourite = a["favourite"]
        actual = payout(favourite, x, 0) + payout(favourite, y, 3)
        swapped = payout(favourite, y, 0) + payout(favourite, x, 3)
        right = (x == a["optimal"]) + (y == b["optimal"])
        hits += right
        both += right == 2
        neither += right == 0
        switches += x != y
        backwards += actual < swapped
        fish += (x == "Fish") + (y == "Fish")
        value += actual
        reverse += swapped
    return dict(
        hits=hits,
        both=both,
        neither=neither,
        fish=fish,
        switches=switches,
        backwards=backwards,
        value=value,
        reverse=reverse,
        random=(value + reverse) / 2,
    )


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
    return dict(FoodEdits=table(edits), FoodReaders=table(readers()), FoodScreen=table(top))
