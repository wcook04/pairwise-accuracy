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
ZERO = "#617991"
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
    """Show how rescaling and the head edit affect two log-loss readouts."""
    width, height = 1070, 405
    el = _svg_open(
        width,
        height,
        "Log loss before and after temperature scaling",
        "At left, multiplying the unedited Qwen3-4B clue scores by 0.35 instead of 0.15 "
        "lowers matched loss and raises shuffled loss without changing any rank. At right, "
        "changes from each unedited model are compared at raw scores and after fitting "
        "temperature on the other topics. Values are in nats per scored prompt.",
    )

    archive = data["archived"]
    rows_by_topic = {topic: [] for topic in clues.TOPICS}
    for row in archive["names"]["unedited"]["rows"]:
        rows_by_topic[row["topic"]].append(row)

    def eval_alpha(alpha):
        log_loss = sum(
            sum(-audit.log_softmax_at(row["z"], row["ti"], alpha) for row in rows) / len(rows)
            for rows in rows_by_topic.values()
        ) / len(rows_by_topic)
        margin = sum(
            sum(alpha * row["margin"] for row in rows) / len(rows) for rows in rows_by_topic.values()
        ) / len(rows_by_topic)
        return log_loss, log_loss + 0.5 * margin

    lx0, lx1, ly0, ly1 = 38.0, 447.0, 119.0, 276.0
    el.append(_text(14, 28, "A. Rescaling with fixed ranks", 23, INK, weight=700))
    el.append(_text(14, 52, "Unedited Qwen3-4B · 48 original clue prompts", 16, MUTED))
    el.append(_line(16, 78, 43, 78, BLUE, 2.8))
    el.append(_text(50, 83, "Matched to cue", 15, INK))
    el.append(_line(200, 78, 227, 78, RUST, 2.8, "6,4"))
    el.append(_text(234, 83, "Random assignment", 15, INK))
    el.append(_text(16, 108, "Log loss (nats per prompt)", 15, MUTED))

    def mx(alpha):
        return lx0 + (alpha - 0.05) / 0.95 * (lx1 - lx0)

    def my(loss):
        return ly1 - (loss - 1.0) / 5.2 * (ly1 - ly0)

    el.append(_rect(mx(0.15), ly0, mx(0.35) - mx(0.15), ly1 - ly0, "#f1f5f9"))
    for loss in (1, 2, 3, 4, 5, 6):
        yy = my(loss)
        el.append(_line(lx0, yy, lx1, yy, GRID))
        el.append(_text(lx0 - 9, yy + 5, str(loss), 15, MUTED, "end"))
    for alpha in (0.15, 0.35, 0.60, 0.80, 1.00):
        xx = mx(alpha)
        example_endpoint = alpha in (0.15, 0.35)
        el.append(_line(xx, ly0, xx, ly1, RULE if example_endpoint else GRID, 1.0))
        el.append(_text(xx, ly1 + 21, f"{alpha:.2f}", 15, MUTED, "middle"))
    el.append(_text((lx0 + lx1) / 2, ly1 + 44, "Inverse temperature α", 16, MUTED, "middle"))

    matched_points, random_points = [], []
    for index in range(48):
        alpha = 0.06 + index * (0.94 / 47)
        matched, random = eval_alpha(alpha)
        matched_points.append((mx(alpha), my(matched)))
        random_points.append((mx(alpha), my(random)))
    el.append(_polyline(matched_points, BLUE, 2.8))
    el.append(_polyline(random_points, RUST, 2.8, "6,4"))

    counterexample = archive["counterexample"]
    start, end = counterexample[0.15], counterexample[0.35]
    for alpha, point in ((0.15, start), (0.35, end)):
        el.append(_circle(mx(alpha), my(point["ll"]), 4.7, BLUE))
        el.append(_circle(mx(alpha), my(point["rnd"]), 4.7, RUST))
    el.append(_text(16, 350, "From α = 0.15 to 0.35", 16, INK, weight=700))
    matched_change = f"{end['ll'] - start['ll']:+.3f}".replace("-", "−")
    el.append(_text(16, 375, f"Matched {matched_change} nats", 16, BLUE))
    el.append(_text(202, 375, f"Random {end['rnd'] - start['rnd']:+.3f} nats", 16, RUST))
    el.append(_line(476, 15, 476, 375, GRID, 1.0))

    rx0, rx1, ry0, ry1 = 652.0, 1032.0, 116.0, 321.0
    el.append(_text(497, 28, "B. Log-loss change after doubling heads", 23, INK, weight=700))
    el.append(_circle(504, 56, 5.1, "#ffffff", SLATE, 2.0))
    el.append(_text(517, 61, "Raw scores", 16, INK))
    el.append(_circle(628, 56, 5.1, BLUE))
    el.append(_text(641, 61, "Leave-one-topic-out temperature scaling", 16, INK))
    el.append(_text(497, 86, "Each temperature is fitted on the other topics.", 16, MUTED))

    regimes = (
        ("4B original names", archive["names"], "doubled"),
        ("4B original letters", archive["letters"], "doubled"),
        ("4B new · eight", data["exp3a"]["res"], "doubled"),
        ("4B new · four", data["exp3a"]["res"], "E_2x"),
        ("1.7B new · eight", data["exp3b"]["res"], "doubled"),
    )

    def rx(delta):
        return rx0 + (delta + 1.25) / 2.9 * (rx1 - rx0)

    for delta in (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
        xx = rx(delta)
        el.append(_line(xx, ry0, xx, ry1, ZERO if delta == 0 else GRID, 1.8 if delta == 0 else 1.0))
        label = f"{delta:+.1f}".replace("-", "−") if delta else "0"
        el.append(_text(xx, ry1 + 21, label, 15, MUTED, "middle"))

    section_rule = ry0 + (ry1 - ry0) * 2 / len(regimes)
    el.append(_line(497, section_rule, 1050, section_rule, GRID))
    for index, (label, arms, edit) in enumerate(regimes):
        baseline, edited = arms["unedited"], arms[edit]
        raw = edited["ll_raw"] - baseline["ll_raw"]
        held_out = edited["loto_ll"] - baseline["loto_ll"]
        yy = ry0 + (index + 0.5) * (ry1 - ry0) / len(regimes)
        el.append(_text(497, yy + 5, label, 15, INK))
        el.append(_line(rx(raw), yy, rx(held_out), yy, RULE, 2.0))
        el.append(_circle(rx(raw), yy, 5.1, "#ffffff", SLATE, 2.0))
        el.append(_circle(rx(held_out), yy, 5.1, BLUE))
        for value, side, color in (
            (raw, 1 if raw >= held_out else -1, SLATE),
            (held_out, -1 if raw >= held_out else 1, BLUE),
        ):
            val = f"{value:+.3f}".replace("-", "−")
            label_x = rx(value) + side * 10
            label_left = label_x - 2 if side > 0 else label_x - 48
            if label_left <= rx(0) <= label_left + 50:
                el.append(_rect(label_left, yy - 9, 50, 17, "#ffffff"))
            el.append(_text(label_x, yy + 5, val, 14, color, "start" if side > 0 else "end"))

    el.append(_text((rx0 + rx1) / 2, 373, "Δ loss (edited − unedited, nats per prompt)", 16, MUTED, "middle"))
    el.append("</svg>")
    return "\n".join(el) + "\n"


def controls_ood_svg(data):
    """Compare selected eight-head edits with their matched groups."""
    width, height = 1070, 466
    el = _svg_open(
        width,
        height,
        "How do the selected heads compare with other groups?",
        "Two rows show Qwen3-4B and Qwen3-1.7B on the same 96 unseen prompts. "
        "Squares show the edit to the eight selected heads. Dots show edits "
        "to nineteen layer-matched groups per model. Changes relative to each "
        "unedited model show the two selected groups lead on scaled margin, "
        "only 1.7B leads on rank benefit and the 4B group loses two correct answers.",
    )
    el.append(_text(16, 32, "How do the selected heads compare with other groups?", 27, INK, weight=700))
    el.append(_text(16, 57, "Change from each unedited model on the same 96 prompts", 18, MUTED))
    el.append(_rect(508, 44, 12, 12, BLUE))
    el.append(_text(528, 57, "Selected eight heads", 17, INK))
    el.append(_circle(716, 50, 5, SLATE))
    el.append(_text(729, 57, "19 layer-matched groups", 17, MUTED))
    el.append(_line(946, 50, 966, 50, ZERO, 1.8, "4,3"))
    el.append(_text(974, 57, "No change", 17, MUTED))

    panels = (
        (
            "loto_D",
            "Scaled cue margin",
            "Change in D · nats",
            23,
            323,
            -0.4,
            0.4,
            (-0.4, -0.2, 0, 0.2, 0.4),
            3,
        ),
        (
            "rank_benefit",
            "Benefit of matching",
            "Extra places gained",
            387,
            687,
            -0.24,
            0.36,
            (-0.2, -0.1, 0, 0.1, 0.2, 0.3),
            3,
        ),
        ("hits", "Correct answers", "Change in hits out of 96", 751, 1045, -6, 5.5, (-6, -4, -2, 0, 2, 4), 0),
    )

    def draw_strip(x0, x1, y_top, lo, hi, ticks, ctrl_vals, target_val, precision):
        """Adapt the original strip panel to shared zero-based comparisons."""
        y_grid0 = y_top + 5
        y_tgt = y_top + 22
        y_ctrl = y_top + 39
        y_axis = y_top + 112

        def sx(value):
            return x0 + (value - lo) / (hi - lo) * (x1 - x0)

        for tick in ticks:
            if tick != 0:
                el.append(_line(sx(tick), y_grid0, sx(tick), y_axis, GRID, 1.0))
            tick_text = (f"{tick:+g}" if tick else "0").replace("-", "−")
            el.append(_text(sx(tick), y_axis + 20, tick_text, 16, MUTED, "middle"))

        baseline = sx(0)
        el.append(_line(baseline, y_grid0, baseline, y_axis, ZERO, 1.7, "4,3"))

        lanes = []
        for value in sorted(ctrl_vals):
            x = sx(value)
            for lane, prev_x in enumerate(lanes):
                if x - prev_x >= 8:
                    lanes[lane] = x
                    break
            else:
                lane = len(lanes)
                lanes.append(x)
            y = y_ctrl + lane * 8
            if y + 3.6 >= y_axis:
                raise ValueError("Control dot stack exceeds the panel height")
            el.append(_circle(x, y, 3.6, SLATE, SLATE, 0.8))

        x = sx(target_val)
        el.append(_rect(x - 6, y_tgt - 6, 12, 12, BLUE))
        value = f"{target_val:+.{precision}f}".replace("-", "−")
        near_right_edge = x > x1 - 64
        left_of_baseline = 0 < baseline - x < 65 and x - x0 > 55
        align = "end" if near_right_edge or left_of_baseline else "start"
        el.append(_text(x + (-10 if align == "end" else 10), y_tgt + 5, value, 18, BLUE, align, 700))

    for _, title, unit, x0, _, _, _, _, _ in panels:
        el.append(_text(x0, 92, title, 22, INK, weight=700))
        el.append(_text(x0, 115, unit, 17, MUTED))

    models = (
        ("Qwen3-4B", "exp3a", extensions.CTRL_SEEDS_4B),
        ("Qwen3-1.7B", "exp3b", extensions.CTRL_SEEDS_17B),
    )
    for (model, data_key, seeds), y in zip(models, (147, 308), strict=True):
        el.append(_line(16, y - 19, 1054, y - 19, RULE, 0.9))
        el.append(_text(23, y, model, 18, INK, weight=700))
        arms = data[data_key]["res"]
        for metric, _, _, x0, x1, lo, hi, ticks, precision in panels:

            def measure(row, metric=metric):
                if metric == "rank_benefit":
                    return row["random_rank"] - row["rank"]
                return row[metric]

            baseline = measure(arms["unedited"])
            controls = [measure(arms[seed]) - baseline for seed in seeds]
            selected = measure(arms["doubled"]) - baseline
            if not all(lo <= value <= hi for value in (*controls, selected)):
                raise ValueError(f"{model} {metric} falls outside the axis")
            draw_strip(x0, x1, y + 8, lo, hi, ticks, controls, selected, precision)

    el.append("</svg>")
    return "\n".join(el) + "\n"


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
    """Adapt the paired answer-line plot, with bars for the normalized probabilities."""
    el = _svg_open(
        960,
        328,
        "Five leading films for cowboy, pixar, rescue",
        "Toy Story moves from second to first, overtaking Titanic. Finding Nemo ranks fifth, then fourth.",
    )
    cells = {r["cell"]: r["name"] for r in read("scores", 768) if clues.key(r) == ("1", "early", "0")}
    names = [cells[c] for c in clues.CELLS]
    colors = {"Toy Story": BLUE, "Titanic": RUST, "Finding Nemo": TEAL}
    ranks = []
    for offset, (label, arm) in zip(
        (0, 572), (("Before", "unedited"), ("Eight heads doubled", "doubled")), strict=True
    ):
        row = next(r for r in data["archived"]["names"][arm]["rows"] if clues.key(r) == ("1", "early", "0"))
        ranked = sorted(zip(names, row["p"], strict=True), key=lambda p: -p[1])[:5]
        assert ranked[0][0] == row["top"]
        el += [
            _text(offset + 8, 30, label, 25, INK, weight=700),
            _line(offset + 8, 48, offset + 381, 48, RULE),
        ]
        ranks.append({})
        for i, (name, p) in enumerate(ranked):
            y = 82 + 48 * i
            ink = colors.get(name, SLATE)
            ranks[-1][name] = y
            el += [
                _text(offset + 8, y + 7, str(i + 1), 19, MUTED),
                _text(offset + 35, y + 7, name, 20, ink, weight=700 if name in colors else 400),
                _rect(offset + 192, y - 8, 119, 16, GRID),
                _rect(offset + 192, y - 8, 119 * p, 16, ink),
                _text(offset + 381, y + 7, f"{p:.1%}", 19, ink, "end", 700),
            ]
    for name, ink in colors.items():
        _answer_line(el, 402, 558, ranks[0][name], ranks[1][name], ink, name == "Finding Nemo")
    el.append(
        _text(8, 320, "Share of probability across all 16 films. Each bar runs from 0 to 100%.", 18, MUTED)
    )
    return _finish(el)


def _matrix(el, x, y, heading, columns, rowlabels, values, fmt, highlight):
    """Adapt Chameleon Active Design's two-by-two task example to a score matrix."""
    cell_w, cell_h = 153, 53
    el += [
        _text(x - 147, y - 60, heading, 23, INK, weight=700),
        _rect(x, y, 2 * cell_w, 2 * cell_h, "#f6f9fc", RULE),
        _line(x, y + cell_h, x + 2 * cell_w, y + cell_h, RULE),
        _line(x + cell_w, y, x + cell_w, y + 2 * cell_h, RULE),
    ]
    for col, name in enumerate(columns):
        el.append(_text(x + (col + 0.5) * cell_w, y - 15, name, 19, INK, "middle", 700))
    for i, label in enumerate(rowlabels):
        top = y + i * cell_h
        el.append(_text(x - 14, top + 34, label, 20, INK, "end"))
        for j, v in enumerate(values[i]):
            left = x + j * cell_w
            active = highlight(i, j)
            if active:
                el.append(_rect(left + 3, top + 3, cell_w - 6, cell_h - 6, "#e9f0ff", BLUE, 2))
            el.append(
                _text(
                    left + cell_w / 2,
                    top + 35,
                    fmt(v),
                    22,
                    BLUE if active else SLATE,
                    "middle",
                    700 if active else 400,
                )
            )


def assignments_svg(data):
    el = _svg_open(
        960,
        272,
        "Read either diagonal of the same prediction matrix",
        "Rows are predictions on cowboy and clownfish. The target diagonal has lower log loss than the swapped diagonal.",
    )
    rows = extensions.keyed(data["archived"]["names"]["unedited"]["rows"])
    pair = [rows["1", "early", s] for s in ("0", "1")]
    values = [[-audit.log_softmax_at(r["z"], r[k]) for k in ("ti", "ri")] for r in pair]
    values[1].reverse()
    for i, (x, title) in enumerate(((156, "A    Intended answers"), (650, "B    Exchanged answers"))):
        _matrix(
            el,
            x,
            94,
            title,
            [r["target"] for r in pair],
            ("cowboy", "clownfish"),
            values,
            lambda v: f"{v:.3f}",
            lambda row, col, offset=i: abs(col - row) == offset,
        )
        chosen = [values[0][i], values[1][1 - i]]
        el.append(
            _text(
                x + 75,
                244,
                f"({chosen[0]:.3f} + {chosen[1]:.3f}) / 2  ≈  {mean(chosen):.3f} nats",
                20,
                INK,
                "middle",
                700,
            )
        )
    el.append(_line(481, 12, 481, 257, GRID, 2))
    return _finish(el)


def mechanisms_svg(data):
    """Read the same two runs by row before exchanging the late vectors."""
    el = _svg_open(
        960,
        366,
        "Patching four late heads in the same Qwen3-4B prompts",
        "Hold the late gain at one. Patching late vectors from the early-doubled run into the clean run adds 0.519 nats. The reverse removes 0.517.",
    )
    scores = data["exp2a"]["res"]
    base = scores["00_clean"]["D"]
    for x, title in ((10, "Donor gain"), (244, "Recipient gain"), (471, "Change in D  ·  nats")):
        el.append(_text(x, 27, title, 21, INK, weight=700))
    conditions = [("00_clean", "10_E_2x"), ("00_clamp_L_to_10", "10_clamp_L_to_00")]
    # Same endpoints as the answer-line comparison. The crossed lines are donor assignments.
    for group, y0 in enumerate((90, 253)):
        el.append(_line(8, y0 - 41, 952, y0 - 41, RULE))
        for idx in (0, 1):
            key = conditions[group][idx]
            early = f"{idx + 1}×"
            y = y0 + idx * 58
            ink = TEAL if idx else SLATE
            source_ink = TEAL if idx ^ group else SLATE
            _answer_line(el, 85, 232, y0 + 58 * (idx ^ group), y, source_ink, source_ink == SLATE)
            el.extend(
                [
                    _text(52, y + 8, f"{idx + 1}×", 24, ink, "end", 700),
                    _text(256, y + 8, early, 24, ink, weight=700),
                ]
            )
            value = scores[key]["D"] - base
            el += [
                _rect(470, y - 11, 383, 22, "#edf2f7"),
                _rect(470, y - 11, 383 * value / 3, 22, BLUE if group else INK),
                _text(940, y + 8, _number(value, 3) if value else "0.000", 22, INK, "end", 700),
            ]
        el.append(
            _text(12, y0 + 99, "Exchange late vectors" if group else "Keep each run’s own vectors", 18, SLATE)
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
    """Use the controls strip's zero lines and marks for six board-level comparisons."""
    el = _svg_open(
        1024,
        431,
        "Changes in raw cue margin and correct answers, board by board",
        "On every board in both models the selected group's raw margin change exceeds the best control. Correct answers can rise or fall.",
    )
    el += [
        _rect(16, 14, 13, 13, BLUE),
        _text(39, 28, "Selected eight", 19, INK),
        _circle(201, 21, 6, SLATE),
        _text(216, 28, "Best of 19 controls on this board", 19, INK),
        _line(539, 20, 575, 20, SLATE, 2, "5,4"),
        _text(587, 28, "No change", 19, INK),
        _text(1009, 28, "16 prompts per board", 19, INK, "end"),
    ]
    for x, model, key in ((152, "Qwen3-4B", "exp3a"), (601, "Qwen3-1.7B", "exp3b")):
        el += [
            _text(x, 73, model, 24, INK, weight=700),
            _text(x + 293, 73, "ΔD", 19, SLATE, "end"),
            _text(x + 395, 73, "Δ hits", 19, SLATE, "end"),
            _line(x - 12, 85, x + 408, 85, RULE),
        ]

        def sx(v, origin=x):
            if not 0 <= v <= 4:
                raise ValueError(f"Displayed margin {v} outside [0,4]")
            return origin + v * 58

        for tick in range(5):
            xx = sx(tick)
            el += [
                _line(xx, 92, xx, 375, SLATE if tick == 0 else GRID, 1.5, "6,5" if not tick else None),
                _text(xx, 407, str(tick), 18, MUTED, "middle"),
            ]
        el.append(_text(x + 260, 407, "nats", 18, MUTED))
        for idx, (topic, change, comparisons, hits) in enumerate(topic_effects(data[key]["res"])):
            y = 115 + 47 * idx
            if key == "exp3a":
                el.append(_text(6, y + 7, topic.title(), 19, INK))
            # Offset the two markers vertically, so the two smallest gaps remain visible.
            xx, xc = sx(change), sx(max(comparisons))
            el.extend(
                [
                    _line(xc, y + 6, xx, y - 6, RULE, 2.5),
                    _circle(xc, y + 6, 5, SLATE),
                    _rect(xx - 6, y - 12, 12, 12, BLUE),
                    _text(x + 308, y + 7, _number(change), 19, BLUE, "end", 700),
                    _text(
                        x + 383,
                        y + 7,
                        _number(hits, 0),
                        21,
                        RUST if hits < 0 else TEAL if hits else MUTED,
                        "end",
                        700,
                    ),
                ]
            )
    return _finish(el)


def betting_svg(data):
    """Show the same held-out Food pair in the two conditions."""
    pairs = bets.validation()
    a, b = next((a, b) for a, b in pairs if tuple(a[k] for k in bets.KEYS) == ("1", "1", "points", "Pizza"))
    el = _svg_open(
        960,
        266,
        "One Food pair before and after deleting head 32.0",
        "Fish twice becomes Pizza twice. With either mapping of choices to rules, mean payout rises from 1.55 to 2.85.",
    )
    for x, arm, title in ((156, "top", "A    Unedited"), (650, "target_1", "B    Head 32.0 zeroed")):
        labels = [a[arm], b[arm]]
        values = [[bets.payout(a["favourite"], name, w) / 100 for w in (0, 3)] for name in labels]
        _matrix(
            el,
            x,
            94,
            title,
            ("Miss pays 0", "Miss pays 3"),
            [f"Bet {i + 1}   {name}" for i, name in enumerate(labels)],
            values,
            lambda v: f"{v:.2f}",
            lambda row, col: col == row,
        )
        payoff = mean([values[0][0], values[1][1]])
        if payoff != mean([values[1][0], values[0][1]]):
            raise ValueError("Example no longer has equal payoffs under both assignments")
        el.append(_text(x + 75, 241, f"Either assignment pays {payoff:.2f} per bet", 20, INK, "middle", 700))
    el.append(_line(481, 12, 481, 257, GRID, 2))
    return _finish(el)


RENDERERS = {
    "movies": movies_svg,
    "assignments": assignments_svg,
    "mechanisms": mechanisms_svg,
    "boards": boards_svg,
    "calibration": calibration_svg,
    "betting": betting_svg,
    "controls_ood": controls_ood_svg,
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
