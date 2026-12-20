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


def omission_effects(arms):
    """Remove one board from both fitting and scoring. Refit on four for each of the other five."""
    topics = extensions.OOD_TOPICS
    groups = {
        arm: {topic: [r for r in arms[arm]["rows"] if r["topic"] == topic] for topic in topics}
        for arm in ("unedited", "doubled")
    }
    for removed in topics:
        kept = [t for t in topics if t != removed]
        clean, edit = (audit.held_out_scores(rows, kept) for rows in groups.values())
        yield removed, *(mean(edit[t][key] - clean[t][key] for t in kept) for key in ("margin", "loss"))


def calibration_svg(data):
    """Plot the confidence-only counterexample and align raw and scaled intervention effects."""
    el = _svg_open(
        1030,
        590,
        "Rescaling changes log loss even when ranks stay fixed",
        "On the original prompts, higher confidence reduces actual loss and raises random loss. "
        "On new boards the eight-head edit raises raw loss in both models and lowers it after scaling. Scaled margins rise and scaled loss falls for all six single-board omissions in each model.",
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
        _text(8, 28, "(a)  Uniform rescaling", 24, INK, weight=700),
        _text(8, 61, "Original 4B predictions · loss in nats", 19, MUTED),
        _line(424, 7, 424, 382, GRID, 2),
        _text(448, 28, "(b)  Head amplification", 24, INK, weight=700),
        _text(448, 61, "Change in matched loss (lower is better)", 19, MUTED),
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
        (("Matched", "ll", BLUE, None), ("Random", "rnd", RUST, "8,6"))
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
    el.extend(
        [
            _text(1010, 375, "Nats per prompt", 18, MUTED, "end"),
            _line(8, 396, 1020, 396, RULE, 1.5),
            _text(8, 431, "(c)  Omit one board and refit", 23, INK, weight=700),
            _line(481, 424, 547, 424, SLATE, 3),
            _circle(481, 424, 4, SLATE),
            _circle(547, 424, 4, SLATE),
            _text(560, 431, "Six omissions (range)", 19, MUTED),
            _rect(807, 417, 14, 14, BLUE),
            _text(834, 431, "All six boards", 19, MUTED),
        ]
    )
    for x, title in ((161, "Change in scaled D"), (609, "Change in scaled loss")):
        el.append(_text(x, 467, title + " (nats)", 20, INK, weight=700))
    for y, key, label in ((500, "exp3a", "4B"), (540, "exp3b", "1.7B")):
        arms = data[key]["res"]
        estimates = list(omission_effects(arms))
        el.append(_text(8, y + 7, label + " · eight", 20, INK))
        for j, (x, field, start, end) in enumerate(((161, "loto_D", 0, 0.55), (609, "loto_ll", -0.21, 0))):
            low, high = min(r[j + 1] for r in estimates), max(r[j + 1] for r in estimates)
            full = arms["doubled"][field] - arms["unedited"][field]
            if min(low, full) < start or max(high, full) > end:
                raise ValueError("Omission outside plotted range")
            if key == "exp3b":
                for tick in (0, 0.25, 0.5) if j == 0 else (-0.2, -0.1, 0):
                    xx = x + 216 * (tick - start) / (end - start)
                    el += [
                        _line(xx, 559, xx, 566, SLATE, 1.5),
                        _text(xx, 584, str(tick).replace("-", "−"), 17, MUTED, "middle"),
                    ]
            a, b, m, zero = [x + 216 * (v - start) / (end - start) for v in (low, high, full, 0)]
            el += [
                _line(x, y, x + 216, y, GRID, 1.5),
                _line(zero, y - 16, zero, y + 16, SLATE, 1.7),
                _line(a, y, b, y, SLATE, 2.8),
                _circle(a, y, 4.2, SLATE),
                _circle(b, y, 4.2, SLATE),
                _rect(m - 7, y - 7, 14, 14, BLUE, "white", 1),
                _text(x + 234, y + 7, f"{_number(low, 3)} to {_number(high, 3)}", 19, MUTED),
            ]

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
        509,
        "The same heads rank differently across outcomes",
        "The 4B group is first on scaled margin, ninth on matching benefit and tied at positions 13 and 14 "
        "on hits. The 1.7B group leads on each measure. Each group is compared with 19 controls.",
    )
    el += [
        _rect(9, 10, 16, 16, BLUE),
        _text(36, 26, "Selected eight", 20, INK),
        _circle(218, 18, 6, SLATE),
        _text(234, 26, "19 controls", 20, INK),
        _line(390, 18, 420, 18, SLATE, 2, "5,4"),
        _text(434, 26, "No change", 20, MUTED),
        _text(1048, 26, "Farther right is better", 20, INK, "end", 700),
    ]
    panels = (
        ("loto_D", "(a)  Scaled margin", "Change in D (nats)", 158, -0.4, 0.4, (-0.4, 0, 0.4), 3),
        (
            "rank_benefit",
            "(b)  Matching benefit",
            "Change in rank advantage",
            475,
            -0.24,
            0.35,
            (-0.2, 0, 0.3),
            3,
        ),
        ("hits", "(c)  Top-1 hits", "Change in hits out of 96", 793, -5.5, 4.5, (-5, 0, 4), 0),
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
            _text(8, y + 36, "Place of 20", 19, SLATE),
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
                        _text(xx, 499, (f"{tick:+g}" if tick else "0").replace("-", "−"), 18, MUTED, "middle")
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
        478,
        "Which film wins on cowboy, pixar, rescue?",
        "On the sixteen-film grid, Toy Story rises from second to first, displacing Titanic. "
        "The paired rival, Finding Nemo, moves from fifth to fourth. Over all 48 prompts, the same 43 win the pairwise comparison. Five more rank first.",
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
        _text(8, 30, "(a)  Film candidates", 24, INK, weight=700),
        _text(1068, 30, "(b)  Rank given cowboy, pixar, rescue", 24, INK, "end", 700),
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
    # Reuse the month-swap boundExample: one aligned column per prompt.
    el.extend(
        [
            _line(8, 357, 1070, 357, RULE, 1.4),
            _text(8, 388, "(c)  All 48 prompts", 23, INK, weight=700),
            _circle(333, 381, 5.2, SLATE),
            _text(349, 388, "Correct both times", 19, MUTED),
            _line(551, 381, 562, 381, SLATE, 2),
            _text(574, 388, "Wrong both times", 19, MUTED),
            _rect(773, 374, 14, 14, BLUE),
            _text(799, 388, "Corrected", 19, BLUE),
            _text(1067, 388, "Total correct", 19, MUTED, "end"),
        ]
    )
    clean, edited = (
        extensions.keyed(data["archived"]["names"][arm]["rows"]) for arm in ("unedited", "doubled")
    )
    keys = sorted(clean, key=lambda a: (int(a[0]), a[1], a[2]))
    for y, label, metric in ((419, "Pairwise", "win"), (457, "Top-1", "hit")):
        el.append(_text(8, y + 7, label, 21, INK))
        for j, k in enumerate(keys):
            xx = 161 + (j // 4) * 64 + (j % 4) * 14
            if clean[k][metric] and not edited[k][metric]:
                raise ValueError("Unexpected regression in the original 48 prompts")
            if clean[k][metric]:
                el.append(_circle(xx, y, 4.7, SLATE))
            elif edited[k][metric]:
                el.append(_rect(xx - 6, y - 6, 12, 12, BLUE))
            else:
                el.append(_line(xx - 5, y, xx + 5, y, SLATE, 2.2))
        n, m = (sum(arm[k][metric] for k in keys) for arm in (clean, edited))
        el.append(_text(1067, y + 7, f"{n} to {m}", 23, BLUE if n != m else INK, "end", 700))
    return _finish(el)


def assignments_svg(data):
    """Trace fixed predictions to the two possible targets, then score the top choice."""
    el = _svg_open(
        1020,
        269,
        "Two ways to score the same two film predictions",
        "Titanic and Finding Nemo score one hit when matched to the clues and zero when swapped. "
        "After doubling, Toy Story and Finding Nemo score two matched hits and zero swapped hits.",
    )
    values = []
    for arm in ("unedited", "doubled"):
        rows = extensions.keyed(data["archived"]["names"][arm]["rows"])
        values.append([rows["1", "early", s] for s in ("0", "1")])
    for i, (x, title) in enumerate(((9, "(a)  Matched"), (529, "(b)  Swapped"))):
        pair = values[0]
        el.extend(
            [
                _text(x, 27, title, 23, INK, weight=700),
                _line(x, 42, x + 478, 42, RULE, 1.6),
                _text(x, 71, "Clue", 19, MUTED),
                _text(x + 122, 71, "First choice", 19, MUTED),
                _text(x + 338, 71, "Scored against", 19, MUTED),
            ]
        )
        for j, r in enumerate(pair):
            y = 103 + j * 49
            end = 103 + (j ^ i) * 49
            ink = TEAL if j else BLUE
            el.append(_text(x, y + 6, ("cowboy", "clownfish")[j], 20, ink, weight=700))
            el.append(_text(x + 122, y + 6, r["top"], 20, INK))
            _answer_line(el, x + 260, x + 320, y, end, ink, j == 1)
            el.append(_text(x + 338, end + 6, pair[j ^ i]["target"], 20, INK))
        el.append(_line(x, 178, x + 478, 178, RULE))
        for idx, rows in enumerate(values):
            hits = sum(r["top"] == rows[j ^ i]["target"] for j, r in enumerate(rows))
            loss = mean(-audit.log_softmax_at(r["z"], r["ri" if i else "ti"]) for r in rows)
            yy = 211 + idx * 39
            el.extend(
                [
                    _text(x, yy, ("Unedited", "Doubled")[idx], 21, INK, weight=700),
                    _text(x + 235, yy, f"{hits} / 2 correct", 21, BLUE if hits else INK, "end", 700),
                    _text(x + 478, yy, f"Loss {loss:.3f} nats", 21, INK, "end"),
                ]
            )
    el.append(_line(507, 6, 507, 259, GRID, 2))
    return _finish(el)


def _branch(el, x, y, tips, ink):
    """Reuse the month-swap branchDiagram's one input and two computation paths."""
    el += [_line(x - 33, y, x, y, ink, 2.5), _circle(x, y, 3.4, ink), _line(x, tips[0], x, tips[1], ink, 2.5)]
    for yy in tips:
        el += [
            _line(x, yy, x + 32, yy, ink, 2.5),
            _polyline([(x + 24, yy - 6), (x + 32, yy), (x + 24, yy + 6)], ink, 2.5),
        ]


def _heat_color(delta):
    """Interpolate linearly from zero to ±2 nats, with contrast-aware numerals."""
    frac = abs(delta) / 2
    if frac > 1:
        raise ValueError("Single-head effect outside the common scale")
    end = (23, 64, 170) if delta >= 0 else (152, 57, 8)
    rgb = tuple(round(a + frac * (b - a)) for a, b in zip((242, 246, 250), end, strict=True))
    linear = [(c / 255 / 12.92) if c <= 10 else ((c / 255 + 0.055) / 1.055) ** 2.4 for c in rgb]
    light = sum(w * c for w, c in zip((0.2126, 0.7152, 0.0722), linear, strict=True))
    return "#{:02x}{:02x}{:02x}".format(*rgb), ("white" if light < 0.18 else "#000000")


def mechanisms_svg(data):
    """Contrast a patch with the recipient's own run in both directions."""
    el = _svg_open(
        1000,
        568,
        "Single-head effects and reciprocal activation patching",
        "Head 21.19 has the largest single-head effect on the margin. Keep the recipient's early gain fixed. Supplying the four late outputs from the doubled run adds "
        "0.519 nats to D. Using the original outputs in the early-doubled run removes 0.517 nats.",
    )
    scores = data["exp2a"]["res"]
    base = scores["00_clean"]["D"]
    # Adapt the original board-choices heatmap with a common, signed scale.
    el += [
        _text(8, 26, "(a)  Single-head interventions", 23, INK, weight=700),
        _text(990, 26, "Change in D (nats)", 20, MUTED, "end"),
        _text(8, 65, "Layer.head", 20, MUTED),
        _text(8, 102, "Ablate (0×)", 21, INK),
        _text(8, 141, "Double (2×)", 21, INK),
    ]
    for i, head in enumerate(extensions.CLUE_HEADS):
        x = 153 + 104 * i + (12 if i >= 4 else 0)
        el.append(_text(x + 50, 65, head, 20, INK, "middle", 700))
        for j, gain in enumerate(("0x", "2x")):
            d = scores[f"{head}_{gain}"]["D"] - base
            shade, ink = _heat_color(d)
            yy = 76 + j * 39
            el.extend(
                [_rect(x, yy, 100, 36, shade), _text(x + 50, yy + 25, _number(d), 21, ink, "middle", 700)]
            )
    el += [
        _text(8, 190, "(b)  Patch all four late heads", 23, INK, weight=700),
        _text(990, 190, "Late gain fixed at 1×", 20, MUTED, "end"),
        '<g transform="translate(0 207)">',
    ]
    for x, title in ((10, "Early heads"), (254, "Late outputs"), (526, "Change in D"), (842, "Patch effect")):
        el.append(_text(x, 30, title, 22, INK, weight=700))
    for x, label in (
        (10, "Layers 21–24"),
        (254, "Layers 29–35"),
        (526, "From unedited"),
        (842, "Nats vs own run"),
    ):
        el.append(_text(x, 57, label, 19, MUTED))
    for row, (own, patch) in enumerate((("00_clean", "00_clamp_L_to_10"), ("10_E_2x", "10_clamp_L_to_00"))):
        y = 142 + 142 * row
        tips = (y - 30, y + 30)
        ink = BLUE if row else SLATE
        el.extend(
            [
                _line(8, y - 68, 992, y - 68, RULE, 1.4),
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
        old, new = (extensions.keyed(scores[k]["rows"]) for k in (own, patch))
        changed = [r["target"] for k, r in old.items() if r["hit"] != new[k]["hit"]]
        if len(changed) != 1:
            raise ValueError("Expected one top-1 correction or regression per patch")
        delta = scores[patch]["D"] - scores[own]["D"]
        el.extend(
            [
                _polyline([(814, tips[0]), (825, tips[0]), (825, tips[1]), (814, tips[1])], SLATE, 1.8),
                _text(912, y - 1, _number(delta, 3), 28, TEAL if delta > 0 else RUST, "middle", 700),
                _text(912, y + 30, ("Lost " if row else "Gained ") + changed[0], 18, INK, "middle", 700),
            ]
        )
    el.append("</g>")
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
        "Raw margin and top-1 changes by test board",
        "Each selected group exceeds its best control in raw margin on all six boards. "
        "Qwen3-4B corrects five mistakes but loses seven previous hits. Qwen3-1.7B gains eight and loses four.",
    )
    el += [
        _rect(11, 13, 14, 14, BLUE),
        _text(36, 28, "Selected eight", 21, INK),
        _line(214, 20, 303, 20, SLATE, 3),
        _circle(214, 20, 4, SLATE),
        _circle(303, 20, 4, SLATE),
        _text(319, 28, "Range of 19 layer-matched controls", 21, INK),
        _rect(708, 10, 18, 20, INK, rx=2),
        _line(712, 20, 722, 20, "white", 2.3),
        _rect(731, 10, 18, 20, INK, rx=2),
        _line(735, 20, 745, 20, "white", 2.3),
        _line(740, 15, 740, 25, "white", 2.3),
        _text(761, 28, "Pairwise result unchanged", 20, INK),
    ]
    for x, model, key in ((153, "(a)  Qwen3-4B", "exp3a"), (631, "(b)  Qwen3-1.7B", "exp3b")):
        arms = data[key]["res"]
        before, after = [extensions.keyed(arms[k]["rows"]) for k in ("unedited", "doubled")]
        el += [
            _text(x, 77, model, 25, INK, weight=700),
            _text(
                x + 431,
                77,
                f"{arms['unedited']['hits']} to {arms['doubled']['hits']} correct",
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
            if not -2 <= v <= 4:
                raise ValueError(f"Displayed margin {v} outside [−2,4]")
            return origin + (v + 2) * 30

        for tick in (-2, 0, 2, 4):
            xx = sx(tick)
            el += [
                _line(xx, 142, xx, 409, RULE if not tick else GRID, 1.5),
                _text(xx, 438, _number(tick, 0), 19, MUTED, "middle"),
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
                    _line(sx(min(comparisons)), y + 6, xc, y + 6, SLATE, 2.8),
                    _circle(sx(min(comparisons)), y + 6, 3.3, SLATE),
                    _circle(xc, y + 6, 3.3, SLATE),
                    _rect(xx - 6.5, y - 12.5, 13, 13, BLUE),
                    _text(x + 245, y + 7, _number(change), 20, BLUE, "end", 700),
                ]
            )
            flips = [int(after[k]["hit"]) - int(r["hit"]) for k, r in before.items() if r["topic"] == topic]
            if len(flips) != 16 or sum(flips) != hits:
                raise ValueError(f"Prompt transitions disagree on {topic}")
            for sign, ink in ((-1, RUST), (1, TEAL)):
                same = sorted(
                    (
                        r["win"] == after[k]["win"]
                        for k, r in before.items()
                        if r["topic"] == topic and int(after[k]["hit"]) - int(r["hit"]) == sign
                    ),
                    reverse=True,
                )
                for j, stable in enumerate(same):
                    symbol = "white" if stable else ink
                    cx = x + 306 + sign * (14 + 21 * j)
                    el.append(_rect(cx - 8, y - 9, 16, 18, ink if stable else "white", ink, 2, rx=2))
                    el.append(_line(cx - 5, y, cx + 5, y, symbol, 2.3))
                    if sign > 0:
                        el.append(_line(cx, y - 5, cx, y + 5, symbol, 2.3))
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
    el += [_line(608, 52, 608, 439, GRID, 2), _text(8, 122, "Board", 20, MUTED)]
    return _finish(el)


def _bet_category(pair, arm):
    """Same choice, optimal in reverse, both optimal, or any other switch."""
    a, b = pair
    if a[arm] == b[arm]:
        return 0
    choices = a[arm], b[arm]
    if choices == (b["optimal"], a["optimal"]):
        return 1
    if choices == (a["optimal"], b["optimal"]):
        return 2
    return 3


def bet_outcomes(pairs, arm):
    categories = [_bet_category(p, arm) for p in pairs]
    return tuple(categories.count(i) for i in range(4))


def _pair_mark(el, x, y, category):
    """The same mark identifies a pair outcome in the grid and its count key."""
    if category == 0:
        el.append(_rect(x, y, 14, 14, "#d7e0e9", SLATE, 1, 1.5))
    elif category == 1:
        el += [
            _rect(x, y, 14, 14, RUST, rx=1.5),
            _line(x + 3, y + 3, x + 11, y + 11, "white", 2),
            _line(x + 3, y + 11, x + 11, y + 3, "white", 2),
        ]
    elif category == 2:
        el += [
            _circle(x + 7, y + 7, 7, TEAL),
            _polyline([(x + 2, y + 7), (x + 6, y + 11), (x + 12, y + 4)], "white", 2.1),
        ]
    else:
        el += [_circle(x + 7, y + 7, 6, "white", SLATE, 1.8), _circle(x + 7, y + 7, 1.5, SLATE)]


def betting_svg(data):
    """Follow a held-out case into a 72-pair unit chart, adapted from the archive's board panels."""
    pairs = bets.validation()
    pair = next(p for p in pairs if tuple(p[0][k] for k in bets.KEYS) == ("1", "1", "points", "Pizza"))
    el = _svg_open(
        1000,
        331,
        "Betting decisions before and after ablating head 32.0",
        "The model chooses Fish under both rules before ablation and Pizza under both after ablation. Repeated bets increase from 55 to 61 of 72 pairs. After ablation, "
        "ten would be correct if exchanged and one gets both bets right.",
    )
    el += [
        _text(8, 25, "(a)  Food, one pair", 23, INK, weight=700),
        _text(480, 25, "(b)  All 72 held-out pairs", 23, INK, weight=700),
        _line(464, 7, 464, 324, GRID, 2),
    ]
    for j, r in enumerate(pair):
        el.append(_text(213 + 152 * j, 78, f"Miss pays {r['wrong_pay']}", 20, MUTED, "middle"))
    for i, (arm, label) in enumerate((("optimal", "Best bet"), ("top", "Unedited"), ("target_1", "Ablated"))):
        y = 118 + i * 54
        el.append(_text(8, y + 7, label, 21, INK, weight=700 if i == 2 else 400))
        for j, r in enumerate(pair):
            correct = r[arm] == r["optimal"]
            ink = TEAL if correct else MUTED
            shade = "#e4f4ee" if correct else "#eff3f7"
            el += [
                _rect(138 + 152 * j, y - 22, 150, 46, shade),
                _text(213 + 152 * j, y + 8, r[arm], 23, ink, "middle", 700 if correct else 400),
            ]
    old, new = (bets.returns([pair], arm)["value"] / 200 for arm in ("top", "target_1"))
    el += [
        _text(8, 287, "Expected payout per bet", 20, MUTED),
        _text(8, 318, f"{old:.2f} before, {new:.2f} after ablation", 23, INK, weight=700),
    ]
    # Sort jointly so the same pair occupies the same cell in the two panels.
    arms = ("top", "target_1")
    outcomes = sorted(
        (tuple(_bet_category(p, a) for a in arms) for p in pairs), key=lambda ab: (ab[1], ab[0])
    )
    if len(outcomes) != 72:
        raise ValueError("Expected 72 held-out pairs")
    for col, (arm, title) in enumerate(zip(arms, ("Unedited", "Ablate 32.0"), strict=True)):
        left = 490 + 260 * col
        el.append(_text(left + 109, 62, title, 21, INK, "middle", 700))
        for i, categories in enumerate(outcomes):
            x, y = left + 18.5 * (i % 12), 77 + 18.5 * (i // 12)
            _pair_mark(el, x, y, categories[col])
        for i, value in enumerate(bet_outcomes(pairs, arm)):
            el.append(_text(left + 110, 222 + i * 32, str(value), 21, INK, "middle", 700))
    el.append(_line(483, 196, 983, 196, RULE))
    for i, name in enumerate(("Repeat", "Swapped", "Both right", "Other")):
        _pair_mark(el, 660, 207 + i * 32, i)
        el.append(_text(687, 222 + i * 32, name, 20, INK))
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
        _text(460, 29, "Change from patching", 21, BLUE, weight=700),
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
        _text(223, 24, "Ablated", 21, INK),
        _text(1050, 24, "Distractor choices out of 48", 21, MUTED, "end"),
    ]
    for model, arm, x, title in (
        ("qwen3-4b", "delete_L32H0", 207, "(a)  Qwen3-4B, head 32.0"),
        ("qwen3-1.7b", "delete_top1", 647, "(b)  Qwen3-1.7B, head 16.6"),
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


def bounds_svg(data):
    """Align additive changes, then show exact attainable payout ranges on a common axis."""
    el = _svg_open(
        1050,
        540,
        "Which gains survive reassignment?",
        "On new 4B boards two hits are lost even as the matching benefit increases by 1.5. "
        "The best attainable number of hits falls from 51 to 45. Food gains 22 hits despite losing "
        "half a hit in matching benefit. The worst payout after ablation beats the best before, "
        "but all remain below most tickets.",
    )
    el.extend(
        [
            _text(8, 27, "(a)  Change in top-1 hits", 24, INK, weight=700),
            _text(957, 27, "Best assignment", 21, INK, "middle", 700),
        ]
    )
    # Each signed column repeats the same linear scale and reserves space for the exact value.
    xs = (260, 465, 684)
    el.extend(
        [
            _text(8, 71, "Task and model", 20, MUTED),
            _text(204, 71, "n", 20, MUTED, "end"),
            _text(423, 71, "=", 26, INK, "middle", 700),
            _text(622, 71, "+", 26, INK, "middle", 700),
            _line(8, 84, 1040, 84, RULE, 1.4),
            _line(850, 3, 850, 252, RULE, 1.4),
            _text(901, 71, "Before", 20, MUTED, "middle"),
            _text(1000, 71, "After", 20, MUTED, "middle"),
        ]
    )
    for x, title in zip(xs, ("Matched", "Random", "Matching benefit"), strict=True):
        el.extend([_text(x + 53, 71, title, 21, INK, "middle", 700), _line(x, 93, x, 249, RULE, 1.6)])
    for i, (name, n, base, edit) in enumerate(extensions.decision_comparisons(data)):
        y = 110 + 42 * i
        el.extend(
            [
                _text(8, y + 7, name, 21, INK, weight=700),
                _text(204, y + 7, str(n), 20, MUTED, "end"),
                _text(920, y + 7, str(base["best"]), 22, INK, "end", 700),
                _line(937, y, 967, y, SLATE, 2),
                _polyline([(960, y - 6), (967, y), (960, y + 6)], SLATE, 2),
                _text(990, y + 7, str(edit["best"]), 22, INK, weight=700),
            ]
        )
        for x, metric in zip(xs, ("matched", "random", "benefit"), strict=True):
            value = edit[metric] - base[metric]
            ink = BLUE if value >= 0 else RUST
            width = 3.6 * value
            if not -24 <= width <= 84:
                raise ValueError("Hit change outside the panel")
            el.extend(
                [
                    _rect(x + min(width, 0), y - 9, abs(width), 18, ink),
                    _text(
                        x + 150, y + 7, _number(value, 0 if value == int(value) else 1), 21, ink, "end", 700
                    ),
                ]
            )
    # The same capped line as in the board comparison, now for feasible reassignment extrema.
    pairs = bets.validation()
    el.extend(
        [
            _line(8, 264, 1040, 264, RULE, 1.4),
            _text(8, 301, "(b)  Food payout per bet", 24, INK, weight=700),
            _line(381, 293, 447, 293, SLATE, 4),
            _line(381, 284, 381, 302, SLATE, 3),
            _line(447, 284, 447, 302, SLATE, 3),
            _text(462, 301, "Worst to best assignment", 20, INK),
            _rect(790, 285, 16, 16, INK),
            _text(819, 301, "Observed", 20, INK),
        ]
    )

    def sx(v):
        return 207 + (v - 2.2) * 1030

    ref = bets.returns(pairs, "favourite")["value"] / (200 * len(pairs))
    el.extend(
        [
            _line(sx(ref), 342, sx(ref), 490, TEAL, 2.5, "6,4"),
            _text(sx(ref), 333, f"Most tickets  {ref:.2f}", 20, TEAL, "middle", 700),
        ]
    )
    edges = []
    for y, arm, title, ink in ((355, "top", "Unedited", SLATE), (462, "target_1", "Ablate 32.0", BLUE)):
        totals = extensions.assignment_totals(bets.pair_payouts(pairs, arm))
        low, mid, high = (totals[k] / (200 * len(pairs)) for k in ("worst", "matched", "best"))
        edges.append(low if edges else high)
        el.extend(
            [
                _text(8, y + 7, title, 21, INK, weight=700),
                _line(sx(low), y, sx(high), y, ink, 5),
                _line(sx(low), y - 10, sx(low), y + 10, ink, 3),
                _line(sx(high), y - 10, sx(high), y + 10, ink, 3),
                _rect(sx(mid) - 8, y - 8, 16, 16, ink, INK, 1.2),
                _text(sx(low) - 13, y + 7, f"{low:.3f}", 20, ink, "end", 700),
                _text(sx(high) + 13, y + 7, f"{high:.3f}", 20, ink, weight=700),
            ]
        )
    a, b = map(sx, edges)
    el.extend(
        [
            _line(a, 370, a, 414, SLATE, 1.7, "4,3"),
            _line(b, 405, b, 447, SLATE, 1.7, "4,3"),
            _line(a, 409, b, 409, INK, 2),
            _polyline([(a + 8, 403), (a, 409), (a + 8, 415)], INK, 2),
            _polyline([(b - 8, 403), (b, 409), (b - 8, 415)], INK, 2),
            _text((a + b) / 2, 396, f"Minimum gain  {edges[1] - edges[0]:.3f}", 20, INK, "middle", 700),
        ]
    )
    el.append(_line(sx(2.2), 495, sx(2.95), 495, RULE, 1.5))
    for tick in (2.2, 2.4, 2.6, 2.8, 2.95):
        el.extend(
            [
                _line(sx(tick), 495, sx(tick), 503, SLATE, 1.5),
                _text(sx(tick), 527, f"{tick:.2f}", 19, MUTED, "middle"),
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
    "bounds": bounds_svg,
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
