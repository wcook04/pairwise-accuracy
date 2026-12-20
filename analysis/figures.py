"""Deterministic pure-stdlib SVG figure generators matching the paper's visual style."""

from html import escape

from . import ROOT, audit, clues, extensions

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
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="background:#ffffff;font-family:{FONT};">',
        f"<title>{escape(title)}</title>",
        f"<desc>{escape(desc)}</desc>",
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
        ("4B new · 8 heads", data["exp3a"]["res"], "doubled"),
        ("4B new · early 4", data["exp3a"]["res"], "E_2x"),
        ("1.7B new · 8 heads", data["exp3b"]["res"], "doubled"),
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
        "Doubling selected attention heads on the six new boards",
        "Two rows show Qwen3-4B and Qwen3-1.7B on the same 96 unseen prompts. "
        "Squares show the edit to the eight selected heads. Dots show edits "
        "to nineteen layer-matched groups per model. Changes relative to each "
        "unedited model are +1.52 and +0.79 nats in cue sensitivity, "
        "−2 and +4 top-1 hits, and −0.146 and −0.095 nats in "
        "leave-one-topic-out log loss, respectively.",
    )
    el.append(_text(16, 32, "Doubling selected attention heads on the six new boards", 27, INK, weight=700))
    el.append(_text(16, 57, "Change from each unedited model on the same 96 prompts", 18, MUTED))
    el.append(_rect(508, 44, 12, 12, BLUE))
    el.append(_text(528, 57, "Selected eight heads", 17, INK))
    el.append(_circle(716, 50, 5, SLATE))
    el.append(_text(729, 57, "19 layer-matched groups", 17, MUTED))
    el.append(_line(946, 50, 966, 50, ZERO, 1.8, "4,3"))
    el.append(_text(974, 57, "No change", 17, MUTED))

    panels = (
        (
            "D",
            "Raw cue sensitivity (ΔD)",
            "Nats · larger response",
            23,
            323,
            -0.75,
            1.75,
            (-0.5, 0, 0.5, 1, 1.5),
            2,
        ),
        (
            "hits",
            "Top-1 hits",
            "Change in correct answers out of 96",
            387,
            687,
            -6,
            5.5,
            (-6, -4, -2, 0, 2, 4),
            0,
        ),
        (
            "loto_ll",
            "Leave-one-topic-out log loss",
            "Nats · lower is better",
            751,
            1045,
            -0.20,
            0.31,
            (-0.2, -0.1, 0, 0.1, 0.2, 0.3),
            3,
        ),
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
            baseline = arms["unedited"][metric]
            controls = [arms[seed][metric] - baseline for seed in seeds]
            selected = arms["doubled"][metric] - baseline
            if not all(lo <= value <= hi for value in (*controls, selected)):
                raise ValueError(f"{model} {metric} falls outside the axis")
            draw_strip(x0, x1, y + 8, lo, hi, ticks, controls, selected, precision)

    el.append("</svg>")
    return "\n".join(el) + "\n"


def mechanisms_svg(data):
    """Measured Qwen3-4B clue intervention effects and betting distractor choices."""
    width, height = 1120, 375
    el = _svg_open(
        width,
        height,
        "Qwen3-4B clue interventions and betting distractor choices",
        "A: Changes in cue sensitivity on 48 original prompts for seven head interventions. "
        "B: Counts of distractor choices out of 48 decisions per betting card, "
        "with unedited weights and after zeroing head 32.0 at the final prompt position.",
    )
    el.append(_text(15, 32, "A. Clue-head interventions", 23, INK, weight=700))
    el.append(_text(15, 57, "48 original clue prompts", 17, MUTED))
    el.append(_text(581, 32, "B. Betting distractor choices", 23, INK, weight=700))
    el.append(_line(556, 12, 556, 351, RULE))

    # Adapt the original horizontal ΔD bars and retain all seven conditions.
    res = data["exp2a"]["res"]
    baseline = res["00_clean"]["D"]
    bars = [
        ("Early four doubled", "10_E_2x", TEAL),
        ("Late four doubled", "01_L_2x", SLATE),
        ("All eight doubled", "11_EL_2x", BLUE),
        ("Early doubled, late held fixed", "10_clamp_L_to_00", TEAL),
        ("All doubled at fixed inputs", "11_frozen_2x", SLATE),
        ("Add one unedited copy", "11_add_clean_copy", SLATE),
        ("Copy late outputs", "00_clamp_L_to_10", SLATE),
    ]
    lx0, lx1 = 263.0, 490.0

    def bx(value):
        return lx0 + value / 3.25 * (lx1 - lx0)

    for tick in (0, 1, 2, 3):
        x = bx(tick)
        el.append(_line(x, 78, x, 286, ZERO if tick == 0 else GRID, 1.5 if tick == 0 else 1.0))
        el.append(_text(x, 306, str(tick), 16, MUTED, "middle"))
    for i, (label, arm, color) in enumerate(bars):
        y = 92 + i * 29
        value = res[arm]["D"] - baseline
        x_end = bx(value)
        el.append(_text(lx0 - 12, y + 5, label, 17, INK, "end"))
        el.append(_rect(lx0, y - 7, x_end - lx0, 14, color, rx=1.5))
        el.append(_text(x_end + 7, y + 5, f"{value:+.2f}", 16, INK, weight=700))
    el.append(_text((lx0 + lx1) / 2, 329, "Change in cue sensitivity ΔD (nats)", 17, MUTED, "middle"))
    el.append(_text(15, 350, "Fixed inputs use unedited head outputs before projection.", 16, MUTED))
    el.append(_text(15, 369, "Copy takes late outputs from the early-only doubling run.", 16, MUTED))

    # Keep the original grouped clean/ablated bars and label true zero counts.
    mb = data["multiboard_bets"]["qwen3-4b"]["full"]
    cards = (
        ("Food (Fish)", "food"),
        ("Animals (Bird)", "animals"),
        ("Countries (Brazil)", "countries"),
        ("Elements (Silver)", "elements"),
    )
    arms = (("clean", RUST), ("delete_L32H0", BLUE))
    rx0, rx1 = 748.0, 1075.0

    def dx(count):
        return rx0 + count / 30 * (rx1 - rx0)

    el.append(_rect(582, 46, 15, 11, RUST, rx=1.5))
    el.append(_text(605, 57, "Unedited", 17, MUTED))
    el.append(_rect(708, 46, 15, 11, BLUE, rx=1.5))
    el.append(_text(731, 57, "Head 32.0 zeroed", 17, MUTED))
    for tick in (0, 10, 20, 30):
        x = dx(tick)
        el.append(_line(x, 78, x, 286, ZERO if tick == 0 else GRID, 1.5 if tick == 0 else 1.0))
        el.append(_text(x, 306, str(tick), 16, MUTED, "middle"))
    for i, (label, slug) in enumerate(cards):
        y = 103 + i * 51
        el.append(_text(rx0 - 12, y + 5, label, 17, INK, "end"))
        for (arm, color), offset in zip(arms, (-9, 9)):
            count = mb[slug][arm]["dist"]
            x_end = dx(count)
            if count:
                el.append(_rect(rx0, y + offset - 6, x_end - rx0, 12, color, rx=1.5))
            el.append(_text(x_end + 7, y + offset + 5, str(count), 16, color, weight=700))
    el.append(_text((rx0 + rx1) / 2, 329, "Distractor choices out of 48", 17, MUTED, "middle"))

    el.append("</svg>")
    return "\n".join(el) + "\n"


def generate_all(data=None):
    d = extensions.summary_data() if data is None else data
    out = {
        "calibration.svg": calibration_svg(d),
        "controls_ood.svg": controls_ood_svg(d),
        "mechanisms.svg": mechanisms_svg(d),
    }
    paper = ROOT / "paper"
    for name, content in out.items():
        (paper / name).write_text(content, encoding="utf-8")
    return out


if __name__ == "__main__":
    generate_all()
    print("Generated paper/calibration.svg, paper/controls_ood.svg, paper/mechanisms.svg")
