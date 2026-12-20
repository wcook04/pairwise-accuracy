"""Deterministic pure-stdlib SVG figure generators matching the paper's visual style."""

from html import escape
from statistics import mean

from . import ROOT, audit, bets, clues, extensions, read

FONT = "-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif"
INK = "#10283f"
MUTED = "#334155"
SLATE = "#52677b"
GRID = "#dbe4ed"
RULE = "#a9bdcc"
BLUE = "#1d4ed8"
TEAL = "#007961"
RUST = "#a3480b"


def _svg_open(w, h, title, desc):
    return [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'role="img" aria-labelledby="title desc" style="background:#ffffff;font-family:{FONT};">'
        ),
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(desc)}</desc>',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
    ]


def _text(x, y, s, size=15, fill=INK, anchor="start", weight=None):
    w = f' font-weight="{weight}"' if weight else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" fill="{fill}"{w}>{escape(s)}</text>'


def _line(x1, y1, x2, y2, stroke=GRID, width=1.0, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width:.1f}"{d}/>'


def _circle(cx, cy, r, fill, stroke=None, sw=1.4):
    st = stroke if stroke else fill
    return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{st}" stroke-width="{sw:.1f}"/>'


def _rect(x, y, w, h, fill, stroke=None, sw=1.0, rx=0):
    st = f' stroke="{stroke}" stroke-width="{sw:.1f}"' if stroke else ""
    rr = f' rx="{rx:.1f}"' if rx else ""
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}"{st}{rr}/>'


def _polyline(pts, stroke, width=2.4, dash=None):
    pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline fill="none" stroke="{stroke}" stroke-width="{width:.1f}" points="{pstr}"{d}/>'


def calibration_svg(data):
    """Plot the confidence-only counterexample and align raw and scaled intervention effects."""
    el = _svg_open(
        1030,
        391,
        "Rescaling changes log loss even when ranks stay fixed",
        "On the original prompts, higher confidence reduces actual loss and raises random loss. "
        "On new boards the eight-head edit raises raw loss in both models and lowers it after scaling.",
    )
    archive = data["archived"]
    rows_by_topic = {topic: [] for topic in clues.TOPICS}
    for row in archive["names"]["unedited"]["rows"]:
        rows_by_topic[row["topic"]].append(row)

    def eval_alpha(alpha):
        actual = mean(
            mean(-audit.log_softmax_at(r["z"], r["ti"], alpha) for r in rows)
            for rows in rows_by_topic.values()
        )
        margin = mean(mean(alpha * r["margin"] for r in rows) for rows in rows_by_topic.values())
        return actual, actual + margin / 2

    el += [
        _text(8, 28, "A    Change confidence only", 24, INK, weight=700),
        _text(8, 61, "Original 4B predictions · loss in nats", 19, MUTED),
        _line(424, 7, 424, 382, GRID, 2),
        _text(448, 28, "B    Double the selected heads", 24, INK, weight=700),
        _text(448, 61, "Change in actual loss · negative is better", 19, MUTED),
    ]

    def my(loss):
        return 307 - (loss - 1.2) * 137

    for loss in (1.5, 2.0, 2.5):
        yy = my(loss)
        el += [_line(51, yy, 300, yy, GRID, 1.5), _text(41, yy + 6, f"{loss:.1f}", 17, MUTED, "end")]
    for x, factor in ((65, 0.15), (286, 0.35)):
        el += [_line(x, 89, x, 309, RULE, 1.5, "6,4"), _text(x, 336, str(factor), 19, INK, "middle", 700)]
    samples = [eval_alpha(0.15 + i * 0.005) for i in range(41)]
    for kind, (name, key, ink, dash) in enumerate(
        (("Actual", "ll", BLUE, None), ("Random", "rnd", RUST, "8,6"))
    ):
        pts = [(65 + i * 221 / 40, my(z[kind])) for i, z in enumerate(samples)]
        el.append(_polyline(pts, ink, 3.5, dash))
        for xx, yy in (pts[0], pts[-1]):
            el.append(_circle(xx, yy, 6, "white" if dash else ink, ink, 2.5))
        delta = archive["counterexample"][0.35][key] - archive["counterexample"][0.15][key]
        yy = pts[-1][1]
        el += [_text(307, yy - 3, name, 20, ink, weight=700), _text(307, yy + 23, _number(delta, 3), 22, ink)]
    el.append(_text(176, 376, "Inverse temperature α", 20, MUTED, "middle"))
    regimes = (
        ("4B names", archive["names"], "doubled"),
        ("4B letters", archive["letters"], "doubled"),
        ("4B · eight", data["exp3a"]["res"], "doubled"),
        ("4B · four", data["exp3a"]["res"], "E_2x"),
        ("1.7B · eight", data["exp3b"]["res"], "doubled"),
    )

    def rx(delta):
        return 668 + delta * 89

    for tick in (-1, 0, 1):
        xx = rx(tick)
        el.extend(
            [
                _line(xx, 107, xx, 349, SLATE if tick == 0 else GRID, 1.6),
                _text(xx, 375, _number(tick, 0), 18, MUTED, "middle"),
            ]
        )
    el += [
        _text(448, 106, "Original", 18, SLATE, weight=700),
        _circle(830, 100, 6, "white", SLATE, 2),
        _text(845, 106, "Raw", 19, SLATE, weight=700),
        _rect(922, 93, 13, 13, BLUE),
        _text(943, 106, "Scaled", 19, BLUE, weight=700),
        _line(445, 200, 1021, 200, RULE),
        _text(448, 227, "New boards", 18, SLATE, weight=700),
    ]
    for (label, arms, edit), y in zip(regimes, (137, 178, 252, 292, 332), strict=True):
        raw, scaled = [arms[edit][k] - arms["unedited"][k] for k in ("ll_raw", "loto_ll")]
        offset = 7 if abs(rx(raw) - rx(scaled)) < 16 else 0
        el += [
            _text(448, y + 7, label, 20, INK),
            _line(rx(raw), y - offset, rx(scaled), y + offset, RULE, 3),
            _circle(rx(raw), y - offset, 6, "white", SLATE, 2.5),
            _rect(rx(scaled) - 6, y + offset - 6, 12, 12, BLUE),
            _text(896, y + 7, _number(raw, 3), 20, SLATE, "end"),
            _text(1010, y + 7, _number(scaled, 3), 21, BLUE, "end", 700),
        ]
    el.append(_text(1010, 375, "Nats per prompt", 18, MUTED, "end"))
    return _finish(el)


def _place(value, others):
    """Inclusive positions, so a tie is visible rather than assigned its last place."""
    first = 1 + sum(other > value for other in others)
    last = 1 + sum(other >= value for other in others)
    return str(first) if first == last else f"{first}–{last}"


def controls_ood_svg(data):
    """One common scale per outcome. Separate the selected mark from the comparison dots."""
    el = _svg_open(
        1060,
        490,
        "The same heads rank differently across outcomes",
        "The 4B group is first on scaled margin, ninth on matching benefit and tied at positions 13 and 14 "
        "on hits. The 1.7B group leads on each measure. Each group is compared with 19 controls.",
    )
    el += [
        _rect(9, 10, 16, 16, BLUE),
        _text(36, 26, "Selected heads", 20, INK),
        _circle(218, 18, 6, SLATE),
        _text(234, 26, "19 controls", 20, INK),
        _line(390, 18, 420, 18, SLATE, 2, "5,4"),
        _text(434, 26, "No change", 20, MUTED),
        _text(1048, 26, "Farther right is better", 20, INK, "end", 700),
    ]
    panels = (
        ("loto_D", "Scaled margin", "Change in D · nats", 158, -0.4, 0.4, (-0.4, 0, 0.4), 3),
        ("rank_benefit", "Benefit of matching", "Extra places gained", 475, -0.24, 0.35, (-0.2, 0, 0.3), 3),
        ("hits", "Correct answers", "Change in hits out of 96", 793, -5.5, 4.5, (-5, 0, 4), 0),
    )
    for _, title, units, left, *_bounds in panels:
        el += [
            _text(left + 118, 76, title, 23, INK, "middle", 700),
            _text(left + 118, 102, units, 19, MUTED, "middle"),
        ]
    models = (
        ("Qwen3-4B", "exp3a", extensions.CTRL_SEEDS_4B),
        ("Qwen3-1.7B", "exp3b", extensions.CTRL_SEEDS_17B),
    )
    for (model, key, seeds), y in zip(models, (153, 330), strict=True):
        el += [
            _line(8, y - 35, 1048, y - 35, RULE, 1.2),
            _text(8, y + 6, model, 21, INK, weight=700),
            _text(8, y + 36, "Rank of 20", 19, SLATE),
        ]
        arms = data[key]["res"]
        for metric, _, _, left, lo, hi, ticks, precision in panels:

            def measure(row, field=metric):
                return row["random_rank"] - row["rank"] if field == "rank_benefit" else row[field]

            baseline = measure(arms["unedited"])
            selected = measure(arms["doubled"]) - baseline
            controls = [measure(arms[k]) - baseline for k in seeds]

            def sx(v, low=lo, high=hi, x0=left):
                if not low <= v <= high:
                    raise ValueError("Control or selected group outside plot limits")
                return x0 + 236 * (v - low) / (high - low)

            el += [
                _text(left + 118, y + 5, _number(selected, precision), 22, BLUE, "middle", 700),
                _text(left + 118, y + 35, _place(selected, controls), 22, INK, "middle", 700),
            ]
            for tick in ticks:
                xx = sx(tick)
                el.append(
                    _line(
                        xx, y + 45, xx, y + 133, SLATE if not tick else GRID, 1.6, "5,4" if not tick else None
                    )
                )
                if key == "exp3b":
                    el.append(
                        _text(xx, 483, (f"{tick:+g}" if tick else "0").replace("-", "−"), 18, MUTED, "middle")
                    )
            el.append(_rect(sx(selected) - 8, y + 44, 16, 16, BLUE))
            lanes = []
            for v in sorted(controls):
                x = sx(v)
                for lane, prev in enumerate(lanes):
                    if x - prev >= 7.4:
                        lanes[lane] = x
                        break
                else:
                    lane = len(lanes)
                    lanes.append(x)
                yy = y + 67 + lane * 7.4
                if yy > y + 138:
                    raise ValueError(f"{model} {metric} has {lane + 1} lanes")
                el.append(_circle(x, yy, 3.3, SLATE, SLATE, 0.4))
    return _finish(el)


def _finish(elements):
    return "\n".join([*elements, "</svg>", ""])


def _number(x, decimals=2):
    return f"{x:+.{decimals}f}".replace("-", "−") if x else "0"


def _answer_line(el, left, right, start, end, ink, dashed=False):
    """Connect named endpoints as in the month-swap study's answerLine."""
    el += [
        _line(left, start, right, end, "white", 8),
        _line(left, start, right, end, ink, 3.5, "9,6" if dashed else None),
        _circle(left, start, 5, ink),
        _rect(right - 5, end - 5, 10, 10, ink),
    ]


def movies_svg(data):
    """The archive's actual 4x4 board and the month-swap study's paired answer lines."""
    from textwrap import wrap

    el = _svg_open(
        1080,
        360,
        "Which film wins on cowboy, pixar, rescue?",
        "On the sixteen-film grid, Toy Story rises from second to first, displacing Titanic. "
        "The paired rival, Finding Nemo, moves from fifth to fourth.",
    )
    key = ("1", "early", "0")
    cells = {r["cell"]: r["name"] for r in read("scores", 768) if clues.key(r) == key}
    names = [cells[c] for c in clues.CELLS]
    before, after = [
        extensions.keyed(data["archived"]["names"][arm]["rows"])[key] for arm in ("unedited", "doubled")
    ]
    styles = {
        before["target"]: (BLUE, "#e5eeff"),
        before["top"]: (RUST, "#fff1e5"),
        before["rival"]: (TEAL, "#e2f4ef"),
    }
    # Keep the grid in prompt order. The right-hand comparison uses rank among all sixteen.
    el += [
        _text(8, 30, "The film board", 26, INK, weight=700),
        _text(1068, 30, "Rank on the same three clues", 26, INK, "end", 700),
    ]
    for i, name in enumerate(names):
        x, y = 8 + 142 * (i % 4), 60 + 72 * (i // 4)
        ink, shade = styles.get(name, (MUTED, "#f5f8fb"))
        el.append(_rect(x, y, 138, 68, shade, ink if name in styles else GRID, 2 if name in styles else 1))
        lines = wrap(name, 12 if len(name) > 13 else 13)
        for j, line in enumerate(lines):
            el.append(
                _text(
                    x + 69,
                    y + 41 + (j - (len(lines) - 1) / 2) * 21,
                    line,
                    19,
                    ink,
                    "middle",
                    700 if name in styles else 400,
                )
            )
    el += [
        _text(600, 76, "Before", 22, INK, weight=700),
        _text(1068, 76, "After doubling", 22, INK, "end", 700),
        _line(600, 89, 1068, 89, RULE, 1.6),
    ]
    ranks = []
    for side, r in enumerate((before, after)):
        ranked = sorted(zip(names, r["p"], strict=True), key=lambda p: -p[1])
        if ranked[0][0] != r["top"]:
            raise ValueError("Movie scores disagree with the recorded answer")
        ranks.append({})
        for i, (name, _) in enumerate(ranked[:5]):
            y = 115 + i * 50
            x = 600 if not side else 900
            color = styles.get(name, (MUTED, None))[0]
            el.append(_text(x, y + 7, str(i + 1), 19, SLATE))
            el.append(_text(x + 24, y + 7, name, 20, color, weight=700 if name in styles else 400))
            ranks[-1][name] = y
    for name, (color, _) in styles.items():
        _answer_line(el, 772, 882, ranks[0][name], ranks[1][name], color, name == before["rival"])
    return _finish(el)


def assignments_svg(data):
    """Trace the two assignments, then plot their exact midpoint on a common loss scale."""
    el = _svg_open(
        960,
        296,
        "Same film predictions, two ways to score them",
        "Exchanging the two answers increases mean log loss from 0.878 to 2.440 nats. "
        "A fair coin gives the midpoint, 1.659 nats.",
    )
    rows = extensions.keyed(data["archived"]["names"]["unedited"]["rows"])
    pair = [rows["1", "early", s] for s in ("0", "1")]
    costs = []
    for i, (x, title) in enumerate(((8, "A    Intended answers"), (504, "B    Exchanged answers"))):
        el += [
            _text(x, 27, title, 23, INK, weight=700),
            _text(x + 446, 27, "Loss", 19, MUTED, "end"),
            _line(x, 41, x + 446, 41, RULE),
        ]
        vals = []
        for j, r in enumerate(pair):
            y = 75 + j * 52
            end = 75 + (j ^ i) * 52
            val = -audit.log_softmax_at(r["z"], r["ri" if i else "ti"])
            vals.append(val)
            ink = TEAL if j else BLUE
            el.append(_text(x + 106, y + 7, ("cowboy", "clownfish")[j], 21, ink, "end", 700))
            _answer_line(el, x + 124, x + 214, y, end, ink, j == 1)
            el.append(_text(x + 230, end + 7, pair[j ^ i]["target"], 20, INK))
            el.append(_text(x + 446, end + 7, f"{val:.3f}", 21, INK, "end", 700))
        costs.append(mean(vals))
    el += [_line(480, 6, 480, 150, GRID, 2), _line(8, 161, 952, 161, RULE)]
    expected = mean(costs)

    def position(z):
        return 128 + (z - costs[0]) / (costs[1] - costs[0]) * 704

    el.append(_line(128, 228, 832, 228, SLATE, 2.5))
    for i, (z, label) in enumerate(
        zip((costs[0], expected, costs[1]), ("A   Actual", "Fair coin", "B   Exchanged"), strict=True)
    ):
        x = position(z)
        ink = (BLUE, INK, RUST)[i]
        el.extend(
            [
                _text(x, 206, label, 21, ink, "middle", 700),
                _circle(x, 228, 8, "white" if i == 1 else ink, ink, 3),
                _text(x, 269, f"{z:.3f} nats", 24, ink, "middle", 700),
            ]
        )
    return _finish(el)


def _branch(el, x, y, tips, ink):
    """Reuse the month-swap branchDiagram's one input and two computation paths."""
    el += [_line(x - 33, y, x, y, ink, 2.5), _circle(x, y, 3.4, ink), _line(x, tips[0], x, tips[1], ink, 2.5)]
    for yy in tips:
        el += [
            _line(x, yy, x + 32, yy, ink, 2.5),
            _polyline([(x + 24, yy - 6), (x + 32, yy), (x + 24, yy + 6)], ink, 2.5),
        ]


def mechanisms_svg(data):
    """Contrast a patch with the recipient's own run in both directions."""
    el = _svg_open(
        1000,
        395,
        "What changes when we replace the late outputs?",
        "Keep the recipient's early gain fixed. Supplying the four late outputs from the doubled run adds "
        "0.519 nats to D. Using the original outputs in the early-doubled run removes 0.517 nats.",
    )
    scores = data["exp2a"]["res"]
    base = scores["00_clean"]["D"]
    for x, title in ((10, "Early heads"), (254, "Late outputs"), (526, "Change in D"), (842, "Patch effect")):
        el.append(_text(x, 30, title, 22, INK, weight=700))
    for x, label in (
        (10, "Layers 21–24"),
        (254, "Layers 29–35"),
        (526, "From unedited"),
        (842, "From own run"),
    ):
        el.append(_text(x, 57, label, 19, MUTED))
    for row, (own, patch) in enumerate((("00_clean", "00_clamp_L_to_10"), ("10_E_2x", "10_clamp_L_to_00"))):
        y = 147 + 156 * row
        tips = (y - 32, y + 32)
        ink = BLUE if row else SLATE
        el.extend(
            [
                _line(8, y - 75, 992, y - 75, RULE, 1.4),
                _text(10, y - 6, "Doubled" if row else "Unedited", 23, ink, weight=700),
            ]
        )
        for h in range(4):
            x = 12 + 32 * h
            el.append(_rect(x, y + 8, 25, 24, ink if row else "#edf2f7", ink, 1.6, 3))
            el.append(_text(x + 12.5, y + 26, f"{1 + row}×", 16, "white" if row else ink, "middle", 700))
        _branch(el, 198, y, tips, ink)
        for patched, (key, yy) in enumerate(zip((own, patch), tips, strict=True)):
            source = ("From unedited run" if row else "From doubled run") if patched else "Keep own outputs"
            value = scores[key]["D"] - base
            bar = BLUE if patched else INK
            el.extend(
                [
                    _text(254, yy + 7, source, 21, bar, weight=700 if patched else 400),
                    _rect(526, yy - 12, 192, 24, "#e8eff5"),
                    _rect(526, yy - 12, 192 * value / 3, 24, bar),
                    _text(801, yy + 7, _number(value, 3) if value else "0.000", 21, bar, "end", 700),
                ]
            )
        delta = scores[patch]["D"] - scores[own]["D"]
        el.extend(
            [
                _polyline([(814, tips[0]), (825, tips[0]), (825, tips[1]), (814, tips[1])], SLATE, 1.8),
                _text(912, y - 1, _number(delta, 3), 28, TEAL if delta > 0 else RUST, "middle", 700),
                _text(912, y + 25, "nats", 18, MUTED, "middle"),
            ]
        )
    return _finish(el)


def topic_effects(arms):
    """Compute within-board contrasts using each board's own unedited baseline."""
    controls = [k for k in arms if k.startswith("ctrl_")]
    if len(controls) != 19:
        raise ValueError("Expected nineteen comparison groups")
    for topic in extensions.OOD_TOPICS:
        rows = {key: [r for r in arm["rows"] if r["topic"] == topic] for key, arm in arms.items()}
        if any(len(rs) != 16 for rs in rows.values()):
            raise ValueError(f"Missing observations on {topic}")
        margin = {key: mean(r["margin"] for r in rs) for key, rs in rows.items()}
        baseline = margin["unedited"]
        hits = sum(int(r["hit"]) for r in rows["doubled"]) - sum(int(r["hit"]) for r in rows["unedited"])
        yield topic, margin["doubled"] - baseline, [margin[k] - baseline for k in controls], hits


def boards_svg(data):
    """Pair-response plot plus the actual number of corrections and regressions."""
    el = _svg_open(
        1080,
        451,
        "Do larger margins agree with corrections?",
        "Each selected group exceeds its best control in raw margin on all six boards. "
        "Qwen3-4B corrects five mistakes but loses seven previous hits. Qwen3-1.7B gains eight and loses four.",
    )
    el += [
        _rect(11, 13, 14, 14, BLUE),
        _text(36, 28, "Selected eight", 21, INK),
        _circle(213, 20, 7, SLATE),
        _text(231, 28, "Best control on this board", 21, INK),
        _text(1067, 28, "16 prompts per board", 20, MUTED, "end"),
    ]
    for x, model, key in ((164, "Qwen3-4B", "exp3a"), (634, "Qwen3-1.7B", "exp3b")):
        arms = data[key]["res"]
        before, after = [extensions.keyed(arms[k]["rows"]) for k in ("unedited", "doubled")]
        el += [
            _text(x, 77, model, 25, INK, weight=700),
            _text(
                x + 431,
                77,
                f"{arms['unedited']['hits']} to {arms['doubled']['hits']} hits",
                23,
                INK,
                "end",
                700,
            ),
            _line(x, 91, x + 432, 91, RULE, 1.5),
            _text(x, 123, "Change in D  ·  nats", 20, MUTED),
            _text(x + 280, 123, "Lost", 19, RUST, "middle", 700),
            _text(x + 354, 123, "Gained", 19, TEAL, "middle", 700),
            _text(x + 432, 123, "Net", 19, MUTED, "end", 700),
        ]

        def sx(v, origin=x):
            if not 0 <= v <= 4:
                raise ValueError(f"Displayed margin {v} outside [0,4]")
            return origin + v * 45

        for tick in range(5):
            xx = sx(tick)
            el += [
                _line(xx, 142, xx, 409, RULE if not tick else GRID, 1.5),
                _text(xx, 438, str(tick), 18, MUTED, "middle"),
            ]
        el.append(_line(x + 306, 142, x + 306, 409, RULE, 1.6))
        for idx, (topic, change, comparisons, hits) in enumerate(topic_effects(arms)):
            y = 162 + 46 * idx
            if key == "exp3a":
                el.append(_text(6, y + 7, topic.title(), 21, INK))
            xx, xc = sx(change), sx(max(comparisons))
            # A small vertical offset keeps a close comparison visible without changing either x value.
            el.extend(
                [
                    _line(xc, y + 6, xx, y - 6, RULE, 2.5),
                    _circle(xc, y + 6, 5.5, SLATE),
                    _rect(xx - 6.5, y - 12.5, 13, 13, BLUE),
                    _text(x + 245, y + 7, _number(change), 20, BLUE, "end", 700),
                ]
            )
            flips = [int(after[k]["hit"]) - int(r["hit"]) for k, r in before.items() if r["topic"] == topic]
            if len(flips) != 16 or sum(flips) != hits:
                raise ValueError(f"Prompt transitions disagree on {topic}")
            for sign, ink in ((-1, RUST), (1, TEAL)):
                for j in range(flips.count(sign)):
                    cx = x + 306 + sign * (14 + 21 * j)
                    el.append(_rect(cx - 9, y - 10, 18, 20, ink, rx=2))
                    el.append(_line(cx - 5, y, cx + 5, y, "white", 2.3))
                    if sign > 0:
                        el.append(_line(cx, y - 5, cx, y + 5, "white", 2.3))
            el.append(
                _text(
                    x + 432,
                    y + 7,
                    _number(hits, 0),
                    22,
                    RUST if hits < 0 else TEAL if hits else MUTED,
                    "end",
                    700,
                )
            )
    el += [_line(615, 52, 615, 439, GRID, 2), _text(8, 122, "Board", 20, MUTED)]
    return _finish(el)


def bet_outcomes(pairs, arm):
    """One mutually exclusive outcome per pair. Reversing a switch may still leave a wrong bet."""
    same = right = reversed_pair = other = 0
    for a, b in pairs:
        if a[arm] == b[arm]:
            same += 1
        elif (a[arm], b[arm]) == (a["optimal"], b["optimal"]):
            right += 1
        elif (a[arm], b[arm]) == (b["optimal"], a["optimal"]):
            reversed_pair += 1
        else:
            other += 1
    return same, reversed_pair, right, other


def betting_svg(data):
    """Follow a held-out case into a 72-pair unit chart, adapted from the archive's board panels."""
    pairs = bets.validation()
    pair = next(p for p in pairs if tuple(p[0][k] for k in bets.KEYS) == ("1", "1", "points", "Pizza"))
    el = _svg_open(
        1000,
        277,
        "A better bet and a missed switch",
        "The model changes Fish twice to Pizza twice. Of 72 pairs after zeroing head 32.0, 61 repeat the bet, "
        "ten would be correct if exchanged and one gets both bets right.",
    )
    el += [
        _text(8, 25, "One pair of bets", 24, INK, weight=700),
        _text(552, 25, "All 72 pairs after zeroing head 32.0", 24, INK, weight=700),
        _line(520, 7, 520, 266, GRID, 2),
    ]
    for j, r in enumerate(pair):
        el.append(_text(229 + 154 * j, 68, f"Miss pays {r['wrong_pay']}", 20, MUTED, "middle"))
    for i, (arm, label) in enumerate(
        (("optimal", "Best bet"), ("top", "Unedited"), ("target_1", "Head zeroed"))
    ):
        y = 102 + i * 54
        el.append(_text(8, y + 7, label, 21, INK, weight=700 if i == 2 else 400))
        for j, r in enumerate(pair):
            correct = r[arm] == r["optimal"]
            ink = TEAL if correct else MUTED
            shade = "#e4f4ee" if correct else "#eff3f7"
            el += [
                _rect(154 + 154 * j, y - 22, 150, 46, shade),
                _text(229 + 154 * j, y + 8, r[arm], 23, ink, "middle", 700 if correct else 400),
            ]
    old, new = (bets.returns([pair], arm)["value"] / 200 for arm in ("top", "target_1"))
    el.append(_text(8, 265, f"Payout per bet rises from {old:.2f} to {new:.2f}.", 21, INK))
    same, back, right, other = bet_outcomes(pairs, "target_1")
    if other or len(pairs) != 72:
        raise ValueError("Expected 72 pairs with no other switches after the edit")
    # Keep each type together, one mark per pair. This is a tally, not prompt order.
    for i in range(len(pairs)):
        x, y = 554 + 22 * (i % 12), 62 + 22 * (i // 12)
        if i < same:
            el.append(_rect(x, y, 17, 17, "#d7e0e9", SLATE, 1, 2))
        elif i < same + back:
            el += [
                _rect(x, y, 17, 17, RUST, rx=2),
                _line(x + 4, y + 4, x + 13, y + 13, "white", 2),
                _line(x + 4, y + 13, x + 13, y + 4, "white", 2),
            ]
        else:
            el += [
                _circle(x + 8.5, y + 8.5, 9, TEAL),
                _polyline([(x + 3, y + 9), (x + 7, y + 13), (x + 14, y + 5)], "white", 2.2),
            ]
    for i, (n, content, ink) in enumerate(
        ((same, "Repeat", SLATE), (back, "Reversed", RUST), (right, "Both right", TEAL))
    ):
        y = 84 + 46 * i
        el += [_text(989, y, str(n), 24, ink, "end", 700), _text(836, y, content, 21, ink)]
    el += [
        _text(552, 230, "Each mark is one pair of bets.", 20, MUTED),
        _text(552, 264, "Only one switch follows the rule.", 21, INK, weight=700),
    ]
    return _finish(el)


def interaction_terms(data):
    """Two exact decompositions of the same factorial interaction, using opposite donor runs."""
    split = data["exp2a"]["splits"]["D"]
    scores = data["exp2a"]["res"]
    held_off = (scores["11_clamp_L_to_01"]["D"] - scores["01_L_2x"]["D"]) - (
        scores["10_clamp_L_to_00"]["D"] - scores["00_clean"]["D"]
    )
    return (
        ("Early heads at 2×", split["I_held"], split["I_transfer"]),
        ("Early heads at 1×", held_off, split["drop_doubled"] - split["clamp_drop"]),
    )


def interaction_svg(data):
    """Use Figure 3's paired bars on a common signed axis for both donor choices."""
    el = _svg_open(
        1000,
        169,
        "Two ways of dividing the same interaction",
        "The two contributions change with the donor. The net early-by-late interaction is +0.166 nats in both cases.",
    )
    el += [
        _text(8, 29, "Donor run", 23, INK, weight=700),
        _text(400, 29, "Late outputs fixed", 21, RUST, "end", 700),
        _text(430, 29, "0", 19, MUTED, "middle"),
        _text(460, 29, "Change from swapping", 21, BLUE, weight=700),
        _text(990, 29, "Sum in nats", 21, INK, "end", 700),
        _line(8, 44, 990, 44, RULE),
        _line(430, 45, 430, 161, SLATE, 1.8),
    ]
    for i, (donor, held, swap) in enumerate(interaction_terms(data)):
        y = 77 + 55 * i
        el.append(_text(8, y + 8, donor, 23, INK))
        for v, ink in ((held, RUST), (swap, BLUE)):
            x = 430 + v * 1160
            el.extend(
                [
                    _rect(min(430, x), y - 19, abs(v) * 1160, 38, ink),
                    _text((430 + x) / 2, y + 8, _number(v, 3), 23, "white", "middle", 700),
                ]
            )
        el.append(_text(968, y + 8, _number(held + swap, 3), 24, INK, "end", 700))
    return _finish(el)


def distractors_svg(data):
    """Compare the two complete arm counts in each board's own group of 48 prompts."""
    el = _svg_open(
        1060,
        240,
        "How often did each model choose the distractor?",
        "Zeroing head 32.0 in 4B removes Fish on Food and leaves Silver unchanged. "
        "The smaller model still chooses Bird 38 times after its own intervention.",
    )
    el += [
        _circle(15, 16, 7, "white", SLATE, 2.5),
        _text(36, 24, "Unedited", 21, INK),
        _rect(196, 9, 14, 14, BLUE),
        _text(223, 24, "Head zeroed", 21, INK),
        _text(1050, 24, "Distractor choices out of 48", 21, MUTED, "end"),
    ]
    for model, arm, x, title in (
        ("qwen3-4b", "delete_L32H0", 207, "Qwen3-4B  ·  head 32.0"),
        ("qwen3-1.7b", "delete_top1", 647, "Qwen3-1.7B  ·  head 16.6"),
    ):
        el.append(_text(x, 64, title, 22, INK, weight=700))
        for val in (0, 12, 24, 36, 48):
            xx = x + val * 5.4
            el.extend([_line(xx, 81, xx, 208, GRID, 1.7), _text(xx, 229, str(val), 17, MUTED, "middle")])
        for i, card in enumerate(extensions.BET_CARDS):
            scores = data["multiboard_bets"][model]["full"][card]
            a, b = (scores[k]["dist"] for k in ("clean", arm))
            y = 96 + 33 * i
            if model == "qwen3-4b":
                el.append(_text(8, y + 6, data["bet_triples"][card][1], 21, INK))
            xa, xb = x + a * 5.4, x + b * 5.4
            dy = 7 if abs(xa - xb) < 15 else 0
            el.extend(
                [
                    _line(xa, y - dy, xb, y + dy, SLATE, 2.4),
                    _circle(xa, y - dy, 6, "white", SLATE, 2.3),
                    _rect(xb - 6, y + dy - 6, 12, 12, BLUE),
                    _text(x + 390, y + 7, f"{a} to {b}", 21, INK, "end", 700),
                ]
            )
    return _finish(el)


RENDERERS = {
    "movies": movies_svg,
    "assignments": assignments_svg,
    "mechanisms": mechanisms_svg,
    "boards": boards_svg,
    "calibration": calibration_svg,
    "betting": betting_svg,
    "controls_ood": controls_ood_svg,
    "interaction": interaction_svg,
    "distractors": distractors_svg,
}


def render(data):
    return {f"{name}.svg": draw(data) for name, draw in RENDERERS.items()}


def generate_all(data=None):
    out = render(extensions.summary_data() if data is None else data)
    for name, content in out.items():
        (ROOT / "paper" / name).write_text(content, encoding="utf-8")
    return out


if __name__ == "__main__":
    print("Generated", ", ".join(generate_all()))
