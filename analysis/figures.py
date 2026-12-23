"""Deterministic pure-stdlib SVG figure generators matching the paper's visual style."""

from html import escape
from statistics import mean

from . import ROOT, audit, bets, clues, extensions, read

# CairoSVG selects only the first family. A platform CSS alias silently loses bold in the PDF.
FONT = "Helvetica,Arial,sans-serif"
INK = "#10283f"
MUTED = "#334155"
SLATE = "#52677b"
GRID = "#dbe4ed"
RULE = "#a9bdcc"
BLUE = "#174cb0"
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


def _rank_label(first, last):
    """Show the full span of a tie on its midpoint."""
    return str(first) if first == last else f"{first}–{last}"


def group_placements(arms, controls):
    """Return inclusive ranks and change from baseline for each group on each axis."""
    keys = ("doubled", *controls)
    if len(keys) != 20 or len(set(keys)) != 20:
        raise ValueError("Expected twenty distinct groups")
    for measure in (lambda r: r["loto_D"], lambda r: r["random_rank"] - r["rank"], lambda r: r["hits"]):
        scores = {key: measure(arms[key]) for key in keys}
        baseline = measure(arms["unedited"])
        yield {
            key: (
                score - baseline,
                1 + sum(v > score for v in scores.values()),
                sum(v >= score for v in scores.values()),
            )
            for key, score in scores.items()
        }


def controls_ood_svg(data):
    """Plot all 20 groups at their correct counts, ordered by scaled margin within each model."""
    el = _svg_open(
        1080,
        588,
        "Does the group with the largest pairwise margin give the most correct answers?",
        "The selected group ranks first by scaled margin in both models. It answers 44 of 96 prompts "
        "correctly in Qwen3-4B (tied for 13th) and 14 in Qwen3-1.7B (first). The group with the "
        "larger margin gets fewer answers right in 47 and 25 of 190 comparisons, respectively.",
    )
    el.extend(
        [
            _rect(11, 10, 17, 17, BLUE),
            _text(40, 26, "Selected group", 21, INK, weight=700),
            _circle(265, 18, 6, SLATE),
            _text(282, 26, "Layer-matched control", 21, INK),
            _line(581, 18, 644, 18, SLATE, 2.4, "8,5"),
            _text(659, 26, "Unedited model", 21, INK),
            _text(1068, 26, "96 prompts", 21, MUTED, "end"),
            _line(540, 48, 540, 394, GRID, 2),
        ]
    )
    for x, panel, model, key, seeds, low in (
        (8, "(a)", "Qwen3-4B", "exp3a", extensions.CTRL_SEEDS_4B, 40),
        (557, "(b)", "Qwen3-1.7B", "exp3b", extensions.CTRL_SEEDS_17B, 4),
    ):
        scores = data[key]["res"]
        ordered, counts = extensions.compare_interventions(scores)
        margins, benefits, accuracy = group_placements(scores, seeds)
        baseline = scores["unedited"]["hits"]
        chosen = scores["doubled"]["hits"]
        _, first, last = accuracy["doubled"]
        placement = f"rank {first}" + (" (tie)" if first != last else "")
        el.extend(
            [
                _text(x, 72, f"{panel}  {model}", 24, INK, weight=700),
                _text(x + 508, 72, f"{chosen} correct · {placement}", 23, BLUE, "end", 700),
                _line(x, 88, x + 510, 88, RULE, 1.6),
                _text(x, 118, "Correct answers", 20, MUTED),
                _text(x + 508, 118, f"Unedited  {baseline}", 20, MUTED, "end"),
            ]
        )

        # Same step per correct answer. A shared x rank avoids overlapping near-equal margins.
        def sx(rank, left=x):
            return left + 55 + (rank - 1) * 23

        def sy(hits, floor=low):
            if not floor <= hits <= floor + 10:
                raise ValueError("Number correct falls outside the displayed axis")
            return 323 - (hits - floor) * 18

        for count in range(low, low + 11, 2):
            el.extend(
                [
                    _text(x + 29, sy(count) + 7, str(count), 19, MUTED, "end"),
                    _line(x + 40, sy(count), x + 509, sy(count), GRID, 1.5),
                ]
            )
        el.append(_line(x + 40, sy(baseline), x + 509, sy(baseline), SLATE, 2.4, "8,5"))
        el.append(f'<g id="{key}-totals">')
        for rank, arm in enumerate(ordered, 1):
            xx, yy = sx(rank), sy(scores[arm]["hits"])
            _, lo, hi = accuracy[arm]
            margin = margins[arm][0]
            benefit = benefits[arm]
            label = (
                f"{'Selected' if arm == 'doubled' else arm} · scaled margin change {_number(margin, 5)} nats "
                f"(rank {rank}) · {scores[arm]['hits']} correct (rank {_rank_label(lo, hi)}) "
                f"· rank benefit change {_number(benefit[0], 3)} places (rank {_rank_label(*benefit[1:])})"
            )
            el.append(f'<g id="{key}-{arm}"><title>{escape(label)}</title>')
            if arm == "doubled":
                el.append(_rect(xx - 10, yy - 10, 20, 20, BLUE, "white", 2))
            else:
                el.append(_circle(xx, yy, 7.4, SLATE, "white", 1.6))
            el.append("</g>")
        el.append("</g>")
        for rank in (1, 5, 10, 15, 20):
            el.append(_text(sx(rank), 353, str(rank), 20, INK, "middle", 700 if rank == 1 else 400))
        el.append(_text(x + 271, 389, "Rank by scaled margin (1 is best)", 21, INK, "middle"))
        # Label each segment directly, with exact integer counts and a common denominator.
        y = 489 if key == "exp3a" else 551
        el.append(_text(8, y + 8, model, 22, INK, weight=700))
        start = 179
        el.append(f'<g id="{key}-comparisons">')
        for i, (value, color) in enumerate(zip(counts, ("#dbe8f7", RUST, "#e7edf2"), strict=True)):
            width = value * 888 / 190
            el.append(_rect(start, y - 23, width - 2, 46, color))
            el.append(
                _text(
                    start + (width - 2) / 2, y + 8, str(value), 23, "white" if i == 1 else INK, "middle", 700
                )
            )
            start += width
        el.append("</g>")
    el.extend(
        [
            _line(8, 407, 1068, 407, RULE, 1.6),
            _text(8, 444, "(c)  Accuracy of the group with the larger margin", 22, INK, weight=700),
        ]
    )
    for x, label, color in ((663, "Higher", "#dbe8f7"), (815, "Lower", RUST), (958, "Tied", "#e7edf2")):
        el.extend([_rect(x, 425, 20, 20, color), _text(x + 29, 443, label, 20, INK)])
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
        506,
        "Which film wins on cowboy, pixar, rescue?",
        "Toy Story rises from second to first (23.4% to 75.2%), displacing Titanic. "
        "The paired rival, Finding Nemo, moves from fifth to fourth. Over all 48 prompts, the correct answer beats its rival on the same 43 prompts and ranks first on five more.",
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
        _text(8, 30, "(a)  The film board", 24, INK, weight=700),
        _text(1068, 30, "(b)  Top five for cowboy, pixar, rescue", 24, INK, "end", 700),
    ]
    for i, name in enumerate(names):
        x, y = 8 + 142 * (i % 4), 60 + 72 * (i // 4)
        ink, shade = styles.get(name, (MUTED, "#f5f8fb"))
        el.append(_rect(x, y, 138, 68, shade, ink if name in styles else GRID, 2 if name in styles else 1))
        lines = wrap(name, 10 if name == before["rival"] else 12 if len(name) > 13 else 13)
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
        _text(897, 76, "After doubling", 22, INK, "start", 700),
        _line(600, 89, 1068, 89, RULE, 1.6),
    ]
    ranks = []
    for side, r in enumerate((before, after)):
        ranked = sorted(zip(names, r["p"], strict=True), key=lambda p: -p[1])
        if ranked[0][0] != r["top"]:
            raise ValueError("Movie scores disagree with the recorded answer")
        ranks.append({})
        for i, (name, prob) in enumerate(ranked[:5]):
            y = 108 + 62 * min(i, 2) + 43 * max(i - 2, 0)
            x = 600 if not side else 897
            color = styles.get(name, (MUTED, None))[0]
            el.append(_text(x, y + 7, str(i + 1), 19, SLATE))
            el.append(_text(x + 24, y + 7, name, 20, color, weight=700 if name in styles else 400))
            if name == before["target"]:
                el.append(_text(x + 24, y + 34, f"{prob:.1%}", 20, color, weight=700))
            ranks[-1][name] = y
    for name, (color, _) in styles.items():
        _answer_line(el, 777, 878, ranks[0][name], ranks[1][name], color, name == before["rival"])
    # Reorder both rows identically. A column still represents a single prompt.
    clean, edited = (
        extensions.keyed(data["archived"]["names"][arm]["rows"]) for arm in ("unedited", "doubled")
    )
    keys = sorted(clean, key=lambda k: (not clean[k]["win"], not clean[k]["hit"], not edited[k]["hit"], k))
    el += [
        _line(8, 357, 1070, 357, RULE, 1.4),
        _text(8, 394, "(c)  Original 48 prompts", 22, INK, weight=700),
        _rect(311, 376, 13, 18, SLATE),
        _text(336, 393, "Correct", 20, MUTED),
        _rect(444, 376, 13, 18, "white", SLATE, 1.6),
        _text(470, 393, "Wrong", 20, MUTED),
        _rect(561, 376, 15, 18, BLUE),
        _line(564, 385, 573, 385, "white", 2),
        _line(568.5, 380, 568.5, 390, "white", 2),
        _text(590, 393, "Corrected", 20, BLUE, weight=700),
        _text(927, 393, "Before", 20, MUTED, "middle"),
        _text(1030, 393, "After", 20, MUTED, "middle"),
    ]
    for y, label, metric in ((433, "Pairwise", "win"), (478, "Top-1", "hit")):
        el.append(_text(9, y + 7, label, 22, INK, weight=700))
        for j, k in enumerate(keys):
            x = 130 + j * 15.2
            old, new = clean[k][metric], edited[k][metric]
            if old and not new:
                raise ValueError("Unexpected regression in the archived 48 prompts")
            if old:
                el.append(_rect(x, y - 11, 12, 22, SLATE))
            elif new:
                el += [
                    _rect(x, y - 14, 13.5, 28, BLUE),
                    _line(x + 2, y, x + 11.5, y, "white", 2),
                    _line(x + 6.75, y - 5, x + 6.75, y + 5, "white", 2),
                ]
            else:
                el.append(_rect(x + 1, y - 10, 10, 20, "white", SLATE, 1.5))
        n, m = (sum(arm[k][metric] for k in keys) for arm in (clean, edited))
        el += [
            _text(927, y + 8, str(n), 25, INK, "middle", 700),
            _line(958, y, 995, y, SLATE, 2.2),
            _polyline([(987, y - 6), (995, y), (987, y + 6)], SLATE, 2.2),
            _text(1030, y + 8, str(m), 25, BLUE if n != m else INK, "middle", 700),
        ]
    return _finish(el)


def assignments_svg(data):
    """Score the same first choices against the original targets and then against their rivals."""
    el = _svg_open(
        1180,
        319,
        "Keep the predictions fixed and exchange the scoring targets",
        "Under matched scoring one hit becomes two. Swapped scoring gives zero hits in both runs. "
        "The expected gain under a fair swap is half a hit. Correct matching adds the other half.",
    )
    values = []
    for arm in ("unedited", "doubled"):
        rows = extensions.keyed(data["archived"]["names"][arm]["rows"])
        values.append([rows["1", "early", s] for s in ("0", "1")])
    changes = []
    # Align the two copies row by row. Only the scoring targets switch rows.
    for i, (x, title) in enumerate(((8, "(a)  Original targets (M)"), (605, "(b)  Swapped targets (C)"))):
        el.extend(
            [
                _text(x, 27, title, 24, INK, weight=700),
                _line(x, 42, x + 563, 42, RULE, 1.7),
                _text(x, 72, "Clue", 21, MUTED),
                _text(x + 112, 72, "Target", 21, INK, weight=700),
                _text(x + 334, 72, "Unedited", 21, MUTED, "middle"),
                _text(x + 488, 72, "Doubled", 21, MUTED, "middle"),
                f'<g id="assignment-{i}">',
            ]
        )
        hits = [0, 0]
        for j, clue in enumerate(("cowboy", "clownfish")):
            yy = 107 + 49 * j
            target = values[0][j ^ i]["target"]
            el.append(_text(x, yy + 7, clue, 20, INK))
            el.append(_text(x + 112, yy + 7, target, 20, INK, weight=700))
            for k, rows in enumerate(values):
                name = rows[j]["top"]
                correct = name == target
                hits[k] += correct
                cx = x + 334 + 154 * k
                el.extend(
                    [
                        _rect(cx - 74, yy - 20, 148, 41, "#deefe9" if correct else "#f1f4f8"),
                        _text(
                            cx,
                            yy + 7,
                            name,
                            20,
                            TEAL if correct else MUTED,
                            "middle",
                            700 if correct else 400,
                        ),
                    ]
                )
        el.append("</g>")
        el.append(_line(x, 190, x + 563, 190, GRID, 1.5))
        el.append(_text(x, 224, "Correct answers", 22, INK, weight=700))
        for j, n in enumerate(hits):
            el.append(_text(x + 334 + 154 * j, 224, f"{n} / 2", 24, BLUE if j else INK, "middle", 700))
        changes.append(hits[1] - hits[0])
    el += [_line(590, 3, 590, 232, GRID, 2), _line(8, 246, 1172, 246, RULE, 1.5)]
    actual, swapped = changes
    random = (actual + swapped) / 2
    for x, title, value, offset in (
        (12, "Observed gain", actual, 178),
        (362, "Random swaps", random, 184),
        (767, "Matching benefit", actual - random, 208),
    ):
        el.append(_text(x, 292, title, 23, INK, weight=700))
        label = _number(value, 0 if value == int(value) else 1)
        el.append(_text(x + offset, 292, f"{label} hit", 24, BLUE, weight=700))
    el.extend([_text(301, 292, "=", 26, INK, weight=700), _text(698, 292, "+", 26, INK, weight=700)])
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
        622,
        "Single-head effects and reciprocal activation patching",
        "Head 21.19 has the largest single-head effect on the margin. Patching late heads from the run with early heads doubled adds "
        "0.519 nats and corrects one answer. Patching in the other direction removes 0.517 nats and introduces one error.",
    )
    scores = data["exp2a"]["res"]
    base = scores["00_clean"]["D"]
    # Adapt the original board-choices heatmap with a common, signed scale.
    el += [
        _text(8, 26, "(a)  Single-head interventions", 23, INK, weight=700),
        _text(990, 26, "Change in D (nats)", 20, MUTED, "end"),
        _text(359, 64, "Early heads", 21, INK, "middle", 700),
        _text(787, 64, "Late heads", 21, INK, "middle", 700),
        _line(153, 75, 565, 75, RULE, 1.8),
        _line(581, 75, 993, 75, RULE, 1.8),
        _text(8, 103, "Layer.head", 20, MUTED),
        _text(8, 140, "Ablate (0×)", 21, INK),
        _text(8, 179, "Double (2×)", 21, INK),
    ]
    for i, head in enumerate(extensions.CLUE_HEADS):
        x = 153 + 104 * i + (12 if i >= 4 else 0)
        el.append(_text(x + 50, 103, head, 20, INK, "middle", 700))
        for j, gain in enumerate(("0x", "2x")):
            d = scores[f"{head}_{gain}"]["D"] - base
            shade, ink = _heat_color(d)
            yy = 114 + j * 39
            el.extend(
                [_rect(x, yy, 100, 36, shade), _text(x + 50, yy + 25, _number(d), 21, ink, "middle", 700)]
            )
    el += [
        _text(8, 228, "(b)  Swap the outputs of the four late heads", 23, INK, weight=700),
        _text(990, 228, "Only early heads are doubled", 20, MUTED, "end"),
        '<g transform="translate(0 245)">',
    ]
    for x, title in (
        (10, "Early heads"),
        (238, "Late head outputs"),
        (506, "Change in D"),
        (825, "Patch effect"),
    ):
        el.append(_text(x, 30, title, 22, INK, weight=700))
    for x, label in (
        (10, "Layers 21–24"),
        (238, "Layers 29–35"),
        (506, "vs unedited model"),
        (825, "vs no patch"),
    ):
        el.append(_text(x, 57, label, 19, MUTED))
    for row, (own, patch) in enumerate((("00_clean", "00_clamp_L_to_10"), ("10_E_2x", "10_clamp_L_to_00"))):
        y = 151 + 146 * row
        tips = (y - 30, y + 30)
        ink = BLUE if row else SLATE
        el.extend(
            [
                _line(8, y - 72, 992, y - 72, RULE, 1.4),
                _text(10, y - 6, "Doubled" if row else "Unedited", 23, ink, weight=700),
            ]
        )
        el.append(_text(10, y + 25, f"Outputs {1 + row}×", 20, ink))
        _branch(el, 182, y, tips, ink)
        for patched, (key, yy) in enumerate(zip((own, patch), tips, strict=True)):
            source = ("From unedited run" if row else "From doubled run") if patched else "No patch"
            value = scores[key]["D"] - base
            bar = BLUE if patched else INK
            el.extend(
                [
                    _text(238, yy + 7, source, 21, bar, weight=700 if patched else 400),
                    _rect(506, yy - 12, 192, 24, "#e8eff5"),
                    _rect(506, yy - 12, 192 * value / 3, 24, bar),
                    _text(781, yy + 7, _number(value, 3) if value else "0.000", 21, bar, "end", 700),
                ]
            )
        old, new = (extensions.keyed(scores[k]["rows"]) for k in (own, patch))
        changed = [k for k, r in old.items() if r["hit"] != new[k]["hit"]]
        if len(changed) != 1:
            raise ValueError("Expected one top-1 correction or regression per patch")
        k = changed[0]
        delta = scores[patch]["D"] - scores[own]["D"]
        el.extend(
            [
                _polyline([(794, tips[0]), (807, tips[0]), (807, tips[1]), (794, tips[1])], SLATE, 1.8),
                _text(
                    904, y - 34, _number(delta, 3) + " nats", 22, TEAL if delta > 0 else RUST, "middle", 700
                ),
                _text(
                    904,
                    y - 3,
                    f"{scores[own]['hits']} to {scores[patch]['hits']} correct",
                    20,
                    INK,
                    "middle",
                    700,
                ),
                _text(904, y + 25, old[k]["top"], 20, MUTED, "middle"),
                _text(904, y + 48, "to " + new[k]["top"], 20, INK, "middle", 700),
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
        600,
        "Raw margin and top-1 changes by test board",
        "On all six boards, the selected group increases the margin more than any control. "
        "Qwen3-4B corrects five mistakes but loses seven previous hits. Qwen3-1.7B gains eight and loses four. On two Astronomy prompts the correct answer gains on its "
        "rival, but Pluto overtakes both Comet and Asteroid.",
    )
    el += [
        _rect(11, 13, 14, 14, BLUE),
        _text(36, 28, "Selected eight", 21, INK),
        _line(200, 20, 267, 20, SLATE, 3),
        _circle(200, 20, 4, SLATE),
        _circle(267, 20, 4, SLATE),
        _text(283, 28, "19 controls (range)", 21, INK),
        _text(510, 28, "Pairwise result", 20, MUTED),
    ]
    for x, label, fill, stroke in ((678, "Unchanged", INK, "white"), (886, "Changed", "white", INK)):
        for j in (0, 1):
            left = x + 23 * j
            el.extend(
                [_rect(left, 10, 18, 20, fill, INK, 1.6, 2), _line(left + 4, 20, left + 14, 20, stroke, 2.3)]
            )
            if j:
                el.append(_line(left + 9, 15, left + 9, 25, stroke, 2.3))
        el.append(_text(x + 53, 28, label, 20, INK))
    for j in (1, 3, 5):
        el.append(_rect(1, 141 + 46 * j, 1078, 42, "#f2f6fa"))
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
            _text(x, 123, "Margin change (nats)", 20, MUTED),
            _text(x + 276, 123, "Lost", 19, RUST, "middle", 700),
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
                el.append(
                    _text(
                        6,
                        y + 7,
                        topic.title() + (" (c)" if topic == "astronomy" else ""),
                        20,
                        INK,
                        weight=700 if topic == "astronomy" else 400,
                    )
                )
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
    # Both orders are in the test set. Show the order with the distinguishing clue last.
    rows = [extensions.keyed(data["exp3a"]["res"][arm]["rows"]) for arm in ("unedited", "doubled")]
    example = [("2", "late", side) for side in ("0", "1")]
    prompt = {clues.key(r): r for r in read("ood_clues", 96)}
    el += [
        _line(6, 458, 1074, 458, RULE, 1.8),
        _text(8, 492, "(c)  Two new errors in 4B", 23, INK, weight=700),
        _text(358, 492, "Target", 20, MUTED, "middle"),
        _text(569, 492, "Log odds vs rival", 20, MUTED, "middle"),
        _text(877, 492, "Top answer before and after", 20, MUTED, "middle"),
        '<g id="astronomy-pair">',
    ]
    for i, k in enumerate(example):
        old, new = (arm[k] for arm in rows)
        y = 528 + 45 * i
        el += [
            _text(8, y + 7, prompt[k]["clues"], 21, INK),
            _text(358, y + 7, old["target"], 21, INK, "middle", 700),
        ]
        for cx, field in ((569, "margin"), (877, "top")):
            el.append(_line(cx - 18, y, cx + 18, y, SLATE, 2))
            el.append(_polyline([(cx + 9, y - 7), (cx + 18, y), (cx + 9, y + 7)], SLATE, 2))
            for dx, r in ((-85, old), (85, new)):
                if field == "margin":
                    el.append(_text(cx + dx, y + 8, _number(r[field], 3), 21, BLUE, "middle", 700))
                else:
                    ink, shade = (TEAL, "#deefe9") if r["hit"] else (RUST, "#fff1e5")
                    el.append(_rect(cx + dx - 57, y - 18, 114, 37, shade))
                    el.append(_text(cx + dx, y + 7, r[field], 21, ink, "middle", 700))
    el.append("</g>")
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


def betting_svg(data):
    """Follow a held-out pair and count the joint outcomes in an annotated transition matrix."""
    pairs = bets.validation()
    pair = next(p for p in pairs if tuple(p[0][k] for k in bets.KEYS) == ("1", "1", "points", "Pizza"))
    el = _svg_open(
        1000,
        331,
        "Betting decisions before and after ablating head 32.0",
        "Switching from Fish to Pizza under both rules raises expected payout from 1.55 to 2.85. "
        "Repeated bets increase from 55 to 61 of 72 pairs. After ablation, "
        "ten would be correct if exchanged and one gets both bets right.",
    )
    el += [
        _text(8, 25, "(a)  Bet and expected payout", 23, INK, weight=700),
        _text(480, 25, "(b)  Pairs before and after ablation", 23, INK, weight=700),
        _line(464, 7, 464, 324, GRID, 2),
    ]
    for j, r in enumerate(pair):
        el.append(_text(189 + 126 * j, 74, f"Miss pays {r['wrong_pay']}", 19, MUTED, "middle"))
    el += [_text(417, 74, "Mean", 19, MUTED, "middle"), '<g id="example-payoffs">']
    for i, (arm, label) in enumerate((("optimal", "Best bet"), ("top", "Unedited"), ("target_1", "Ablated"))):
        y = 121 + i * 81
        el.append(_text(8, y + 8, label, 21, INK, weight=700 if i == 2 else 400))
        for j, r in enumerate(pair):
            correct = r[arm] == r["optimal"]
            ink = TEAL if correct else MUTED
            shade = "#e4f4ee" if correct else "#eff3f7"
            payout = bets.payout(r["favourite"], r[arm], int(r["wrong_pay"])) / 100
            cx = 189 + 126 * j
            el += [
                _rect(cx - 60, y - 35, 120, 73, shade),
                _text(cx, y - 6, r[arm], 21, ink, "middle", 700 if correct else 400),
                _text(cx, y + 23, f"{payout:.2f}", 21, ink, "middle"),
            ]
        value = bets.returns([pair], arm)["value"] / 200
        el.append(_text(417, y + 8, f"{value:.2f}", 22, INK, "middle", 700))
    el.append("</g>")
    # An empty before-row and empty after-column remain explicit, including the zero counts.
    outcomes = [(_bet_category(p, "top"), _bet_category(p, "target_1")) for p in pairs]
    names = ("Repeat", "Reverse", "Optimal", "Other")
    el.extend(
        [
            _text(486, 78, "Before", 20, INK, weight=700),
            _text(784, 54, "After ablation", 19, BLUE, "middle", 700),
            _text(968, 78, "Total", 19, MUTED, "middle"),
        ]
    )
    for i, name in enumerate(names):
        el.append(_text(641 + i * 82, 80, name, 18, INK, "middle"))
    for j, (name, total) in enumerate(zip(names, bet_outcomes(pairs, "top"), strict=True)):
        y = 113 + 44 * j
        el.append(f'<g id="before-{name.lower()}">')
        el.append(_text(486, y + 7, name, 20, INK))
        for i in range(4):
            value = outcomes.count((j, i))
            # The square-root scale keeps the low counts distinguishable. Print exact values too.
            shade, ink = _heat_color(2 * (value / len(pairs)) ** 0.5)
            x = 641 + i * 82
            el.extend(
                [
                    _rect(x - 39, y - 20, 78, 40, shade if value else "#f5f7fa"),
                    _text(x, y + 8, str(value), 22, ink if value else SLATE, "middle", 700 if value else 400),
                ]
            )
        el.append(_text(968, y + 8, str(total), 22, INK, "middle", 700))
        el.append("</g>")
    el.extend(
        [
            _line(486, 275, 991, 275, RULE, 1.6),
            _line(929, 61, 929, 322, RULE, 1.5),
            '<g id="after-totals">',
            _text(486, 309, "Total", 20, INK, weight=700),
        ]
    )
    for i, total in enumerate(bet_outcomes(pairs, "target_1")):
        el.append(_text(641 + i * 82, 309, str(total), 23, BLUE, "middle", 700))
    el.append(_text(968, 309, str(len(pairs)), 22, INK, "middle", 700))
    el.append("</g>")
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
        575,
        "Which gains survive reassignment?",
        "On new 4B boards two hits are lost even as the matching benefit increases by 1.5. "
        "The best attainable number of hits falls from 51 to 45. Food gains 22 hits despite losing "
        "half a hit in matching benefit. The worst payout after ablation beats the best before, "
        "but all remain below most tickets.",
    )
    el += [
        _text(8, 27, "(a)  Correct answers before and after", 24, INK, weight=700),
        _text(810, 27, "Change in correct answers", 21, INK, "middle", 700),
        _line(8, 43, 513, 43, RULE, 1.6),
        _line(535, 43, 1040, 43, RULE, 1.6),
        _text(8, 74, "Task and model", 20, MUTED),
        _text(206, 74, "n", 20, MUTED, "end"),
        _text(297, 74, "Observed", 21, INK, "middle", 700),
        _text(451, 74, "Best order", 21, INK, "middle", 700),
        _line(525, 51, 525, 251, GRID, 1.6),
    ]
    xs = (602, 770, 953)
    for x, title in zip(xs, ("Matched", "Random", "Matching benefit"), strict=True):
        el.append(_text(x, 74, title, 21, INK, "middle", 700))
    for i, (name, n, base, edit) in enumerate(extensions.decision_comparisons(data)):
        y = 110 + i * 41
        if i % 2:
            el.append(_rect(1, y - 20, 1048, 40, "#f2f6fa"))
        el.extend(
            [
                _text(8, y + 7, name, 21, INK, weight=700),
                _text(206, y + 7, str(n), 20, MUTED, "end"),
                _text(687, y + 7, "=", 23, SLATE, "middle"),
                _text(855, y + 7, "+" if edit["benefit"] >= base["benefit"] else "−", 23, SLATE, "middle"),
            ]
        )
        for x, field in ((297, "matched"), (451, "best")):
            el += [
                _text(x - 24, y + 7, str(base[field]), 22, MUTED, "end"),
                _line(x - 15, y, x + 15, y, SLATE, 2),
                _polyline([(x + 8, y - 6), (x + 15, y), (x + 8, y + 6)], SLATE, 2),
                _text(x + 24, y + 7, str(edit[field]), 22, INK, weight=700),
            ]
        for x, metric in zip(xs, ("matched", "random", "benefit"), strict=True):
            value = edit[metric] - base[metric]
            ink = BLUE if value >= 0 else RUST
            magnitude = abs(value) if metric == "benefit" else value
            label = _number(magnitude, 0 if value == int(value) else 1).lstrip("+")
            el.append(_text(x, y + 7, label, 22, ink, "middle", 700))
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
            _text(1037, 333, f"Always bet on 54 tickets  {ref:.2f}", 20, TEAL, "end", 700),
        ]
    )
    edges = []
    for y, arm, title, ink in ((355, "top", "Unedited", SLATE), (462, "target_1", "Ablate head 32.0", BLUE)):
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
                _text(sx(mid), y + 37, f"{mid:.3f}", 20, ink, "middle", 700),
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
    el.append(_line(sx(2.2), 530, sx(2.95), 530, RULE, 1.5))
    for tick in (2.2, 2.4, 2.6, 2.8, 2.95):
        el.extend(
            [
                _line(sx(tick), 530, sx(tick), 538, SLATE, 1.5),
                _text(sx(tick), 562, f"{tick:.2f}", 19, MUTED, "middle"),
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
