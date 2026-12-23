"""Compute the study comparisons from saved model outputs and format the tables."""

from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean, pstdev

from . import audit, bets, clues, paired, read, table

OOD_TOPICS = ("animals", "astronomy", "elements", "instruments", "landmarks", "sports")
BET_CARDS = ("food", "animals", "countries", "elements")
CLUE_HEADS = ("21.19", "22.11", "23.26", "24.29", "29.6", "29.11", "30.5", "35.25")
CTRL_SEEDS_4B = tuple(f"ctrl_{s}" for s in range(53001, 53020))
CTRL_SEEDS_17B = tuple(f"ctrl_{s}" for s in range(61001, 61020))


def _load_wide_scores(csv_name, expected_rows, arm_names):
    by_arm = {a: defaultdict(dict) for a in arm_names}
    for r in read(csv_name, expected_rows):
        k = (r["pair"], r["order"], r["side"])
        nm = r["name"]
        if nm in by_arm[arm_names[0]][k]:
            raise ValueError(f"Repeated {nm} for {k} in {csv_name}")
        for a in arm_names:
            by_arm[a][k][nm] = float(r[a])
    return by_arm


def _insert_payoff(groups, key, payout, scores):
    if payout not in (0, 3) or payout in groups.setdefault(key, {}):
        raise ValueError(f"Invalid or duplicate payoff {payout} for {key}")
    groups[key][payout] = scores


def _bet_pairs(groups, baseline, count):
    if len(groups) != count or groups.keys() != baseline.keys():
        raise ValueError("Betting conditions differ between arms")
    if any(pair.keys() != {0, 3} for pair in groups.values()):
        raise ValueError("Incomplete payoff pair")
    return [(key[-1], pair[0], pair[3]) for key, pair in sorted(groups.items())]


def archived_unified():
    """Unified calibrated log-loss, LOTO, Blackwell, and exact sign-flip audit on archived CSVs + bet_scores.csv."""
    cases = read("clues", 48)
    boards, maps = defaultdict(dict), defaultdict(dict)
    for r in read("scores", 768):
        boards[clues.key(r)][r["cell"]] = r
    for r in read("letters", 576):
        maps[clues.key(r), r["setting"]][int(r["map"])] = r

    # 1. Archived Names (48 prompts)
    name_scores = {a: {} for a in ("unedited", "doubled", "zeroed")}
    for c in cases:
        b = boards[clues.key(c)]
        for a, scores in name_scores.items():
            scores[clues.key(c)] = {b[cell]["name"]: float(b[cell][a]) for cell in clues.CELLS}
    n_u = audit.eval_clue_arm(cases, name_scores["unedited"], clues.TOPICS)
    n_d = audit.eval_clue_arm(
        cases, name_scores["doubled"], clues.TOPICS, base_scores_by_case=name_scores["unedited"]
    )
    n_z = audit.eval_clue_arm(
        cases, name_scores["zeroed"], clues.TOPICS, base_scores_by_case=name_scores["unedited"]
    )

    # Exact temperature-scaling counterexample on unedited scores.csv
    def scaled_unedited(alpha):
        by_t = defaultdict(list)
        for r in n_u["rows"]:
            z = [alpha * x for x in r["z"]]
            ll = -audit.log_softmax_at(z, r["ti"], 1.0)
            m = z[r["ti"]] - z[r["ri"]]
            by_t[r["topic"]].append((ll, m, ll + 0.5 * m))
        return {
            "alpha": alpha,
            "ll": mean(mean(x[0] for x in by_t[t]) for t in clues.TOPICS),
            "D": mean(mean(x[1] for x in by_t[t]) for t in clues.TOPICS),
            "rnd": mean(mean(x[2] for x in by_t[t]) for t in clues.TOPICS),
        }

    counterexample = {a: scaled_unedited(a) for a in (0.15, 0.35, 1.0)}

    # 2. Archived Letters (192 prompts + 24 layout-averaged pairs for Blackwell)
    let_cases = []
    let_scores = {a: {} for a in ("unedited", "doubled", "zeroed")}
    for c in cases:
        b = boards[clues.key(c)]
        for i in range(4):
            lc = dict(c, order=f"{c['order']}_m{i}")
            let_cases.append(lc)
            lk = (lc["pair"], lc["order"], lc["side"])
            for a, scores in let_scores.items():
                m = maps[clues.key(c), a][i]
                scores[lk] = {b[cell]["name"]: float(m[cell]) for cell in clues.CELLS}
    l_u = audit.eval_clue_arm(let_cases, let_scores["unedited"], clues.TOPICS)
    l_d = audit.eval_clue_arm(let_cases, let_scores["doubled"], clues.TOPICS)
    l_z = audit.eval_clue_arm(let_cases, let_scores["zeroed"], clues.TOPICS)

    # Layout-averaged decoded cell distributions (24 pairs) for exact Blackwell
    avg_let = {a: defaultdict(lambda: [0.0] * 16) for a in ("unedited", "doubled")}
    for c in cases:
        for i in range(4):
            for a in ("unedited", "doubled"):
                m = maps[clues.key(c), a][i]
                p = audit.softmax([float(m[cell]) for cell in clues.CELLS])
                vec = avg_let[a][clues.key(c)]
                for j in range(16):
                    vec[j] += 0.25 * p[j]
    ldom = llost = linc = 0
    lap, laq = [], []
    for pair in range(12):
        for order in ("early", "late"):
            dpq, dqp = audit.blackwell_deficiency(
                avg_let["doubled"][(str(pair), order, "0")],
                avg_let["doubled"][(str(pair), order, "1")],
                avg_let["unedited"][(str(pair), order, "0")],
                avg_let["unedited"][(str(pair), order, "1")],
            )
            lap.append(dpq)
            laq.append(dqp)
            if dpq > 1e-4 and dqp <= 1e-4:
                ldom += 1
            elif dqp > 1e-4 and dpq <= 1e-4:
                llost += 1
            elif dpq > 1e-4 and dqp > 1e-4:
                linc += 1
    l_d["bw_avg"] = {
        "dom": ldom,
        "lost": llost,
        "incomp": linc,
        "pos": mean(lap),
        "neg": mean(laq),
        "net": mean(lap) - mean(laq),
    }

    # 3. Exact 12-roll sign-flip p-values & JS chain rule on archived Names
    by_roll = defaultdict(list)
    topic_roll_counts = defaultdict(set)
    for ru, rd in zip(n_u["rows"], n_d["rows"], strict=True):
        by_roll[int(ru["pair"])].append((ru, rd))
        topic_roll_counts[ru["topic"]].add(int(ru["pair"]))
    w_roll = {
        rid: 1.0 / (len(clues.TOPICS) * len(topic_roll_counts[by_roll[rid][0][0]["topic"]]))
        for rid in sorted(by_roll)
    }
    dD_w = [w_roll[r] * mean(rd["margin"] - ru["margin"] for ru, rd in by_roll[r]) for r in sorted(by_roll)]
    # A descriptive reference distribution under roll-wise sign symmetry.
    # We never flip losses after fitting separate scales on the same labels.
    pvals = {"D": audit.exact_sign_flip_pvalue(dD_w, "greater")}

    js_full = mean(
        audit.js_divergence_bits(ru["p"], rd["p"]) for ru, rd in zip(n_u["rows"], n_d["rows"], strict=True)
    )
    js_corr = mean(
        audit.js_divergence_bits([ru["p_t"], 1.0 - ru["p_t"]], [rd["p_t"], 1.0 - rd["p_t"]])
        for ru, rd in zip(n_u["rows"], n_d["rows"], strict=True)
    )

    # 4. Archived 72 validation bet pairs from data/bet_scores.csv
    items16 = [
        "Pizza",
        "Potatoes",
        "Fish",
        "Cake",
        "Pasta",
        "Salad",
        "Soup",
        "Bread",
        "Eggs",
        "Cheese",
        "Fruit",
        "Sausage",
        "Chicken",
        "Ice Cream",
        "Chocolate",
        "Beef",
    ]
    others13 = [it for it in items16 if it not in ("Pizza", "Fish", "Cake")]
    ord16 = ["Pizza", "Fish", "Cake", *others13]
    bet_by_arm = defaultdict(dict)
    for r in read("bet_scores", 720):
        k = (int(r["grid"]), int(r["table"]), r["frame"], r["favourite"])
        _insert_payoff(bet_by_arm[r["arm"]], k, int(r["wrong_pay"]), [float(r[it]) for it in ord16])
    bet_res = {}
    clean_pairs = _bet_pairs(bet_by_arm["clean"], bet_by_arm["clean"], 72)
    bet_res["clean"] = audit.eval_bet_pairs(clean_pairs, "Pizza", "Fish", "Cake")
    for arm in ("target_1", "control_1", "target_joint", "control_joint"):
        apairs = _bet_pairs(bet_by_arm[arm], bet_by_arm["clean"], 72)
        bet_res[arm] = audit.eval_bet_pairs(
            apairs, "Pizza", "Fish", "Cake", base_dists=bet_res["clean"]["dists"]
        )

    return {
        "names": {"unedited": n_u, "doubled": n_d, "zeroed": n_z},
        "letters": {"unedited": l_u, "doubled": l_d, "zeroed": l_z},
        "bets": bet_res,
        "counterexample": counterexample,
        "pvals": pvals,
        "js": {"full": js_full, "corr": js_corr, "err_share": (js_full - js_corr) / js_full},
    }


def exp1_controls():
    """Exp 1: Full 16-way scoring of 19 matched controls + missing knockouts on 48 original prompts."""
    cases = read("clues", 48)
    arms = (
        "unedited",
        "doubled",
        "zeroed",
        "xor_specific_0x",
        "naming_specific_0x",
        "random_knockout_0x",
        *CTRL_SEEDS_4B,
    )
    by_arm = _load_wide_scores("controls_16way", 768, arms)
    base = by_arm["unedited"]
    res = {a: audit.eval_clue_arm(cases, by_arm[a], clues.TOPICS, base_scores_by_case=base) for a in arms}

    ctrls = [res[c] for c in CTRL_SEEDS_4B]
    tgt = res["doubled"]
    ranks = {}
    for metric, hb in (
        ("D", True),
        ("hits", True),
        ("wins", True),
        ("both", True),
        ("ll_raw", False),
        ("cal_ll", False),
        ("loto_ll", False),
        ("p_act", True),
        ("p_adv", True),
    ):
        cv = [c[metric] for c in ctrls]
        tv = tgt[metric]
        ranks[metric] = {
            "target": tv,
            "min": min(cv),
            "max": max(cv),
            "mean": mean(cv),
            "rank": 1 + sum((v >= tv if hb else v <= tv) for v in cv),
        }
    cbw = [c["bw"]["net"] for c in ctrls]
    tbw = tgt["bw"]["net"]
    ranks["bw_net"] = {
        "target": tbw,
        "min": min(cbw),
        "max": max(cbw),
        "mean": mean(cbw),
        "rank": 1 + sum(v >= tbw for v in cbw),
    }

    u_hits, u_wins = res["unedited"]["hits"], res["unedited"]["wins"]
    opp_sign = sum((c["hits"] - u_hits) * (c["wins"] - u_wins) < 0 for c in ctrls)
    zero_hit_neg_win = sum((c["hits"] == u_hits) and (c["wins"] < u_wins) for c in ctrls)
    return {
        "res": res,
        "ranks": ranks,
        "opp_sign": opp_sign,
        "zero_hit_neg_win": zero_hit_neg_win,
        "by_arm_raw": by_arm,
    }


def exp2a_mechanisms(exp1_raw):
    """Single-head and factorial edits, activation clamps and final-position readouts."""
    cases = read("clues", 48)
    s_arms = tuple(f"{h}_{m}" for m in ("2x", "0x") for h in CLUE_HEADS)
    c_arms = (
        "10_E_2x",
        "01_L_2x",
        "11_frozen_2x",
        "11_add_clean_copy",
        "10_clamp_L_to_00",
        "11_clamp_L_to_01",
        "00_clamp_L_to_10",
        "01_clamp_L_to_11",
    )
    by_arm = _load_wide_scores("mechanisms_scores", 768, s_arms + c_arms)
    base = exp1_raw["unedited"]
    res = {
        "00_clean": audit.eval_clue_arm(
            cases, base, clues.TOPICS, base_scores_by_case=base, compute_loto=False
        ),
        "11_EL_2x": audit.eval_clue_arm(
            cases, exp1_raw["doubled"], clues.TOPICS, base_scores_by_case=base, compute_loto=False
        ),
    }
    for a in s_arms + c_arms:
        res[a] = audit.eval_clue_arm(
            cases, by_arm[a], clues.TOPICS, base_scores_by_case=base, compute_loto=False
        )

    # Effects are outcome contrasts, conditional on the chosen donor and gain.
    splits = {}
    for metric in ("D", "ll_raw", "p_act"):
        y00 = res["00_clean"][metric]
        y10 = res["10_E_2x"][metric]
        y01 = res["01_L_2x"][metric]
        y11 = res["11_EL_2x"][metric]
        c0 = res["10_clamp_L_to_00"][metric]
        r0 = res["00_clamp_L_to_10"][metric]
        r1 = res["01_clamp_L_to_11"][metric]
        yfrz = res["11_frozen_2x"][metric]
        yadd = res["11_add_clean_copy"][metric]
        tot = y11 - y00
        I_tot = y11 - y01 - y10 + y00
        I_held = (y11 - r1) - (y10 - r0)
        splits[metric] = {
            "total": tot,
            "E_only": y10 - y00,
            "drop_doubled": y11 - res["11_clamp_L_to_01"][metric],
            "L_only": y01 - y00,
            "E_share": (y10 - y00) / tot,
            "frozen": yfrz - y00,
            "add_copy": yadd - y00,
            "live_frozen_ratio": (tot - (yfrz - y00)) / tot,
            "I_tot": I_tot,
            "I_held": I_held,
            "I_transfer": (r1 - y01) - (r0 - y00),
            "clamp_drop": y10 - c0,
            "transferred": res["00_clamp_L_to_10"][metric] - y00,
        }

    # Head anatomy CSV
    anat_clue, anat_spk, anat_bet = {}, {}, {}
    for r in read("head_anatomy", 28):
        if r["kind"] == "clue_head":
            anat_clue[r["key"]] = {
                "group": r["group"],
                "dla_t": float(r["val1"]),
                "dla_r": float(r["val2"]),
                "dla_tr": float(r["val3"]),
                "dla_o": float(r["val4"]),
                "attn_t": float(r["attn1"]),
                "attn_r": float(r["attn2"]),
                "attn_cue": float(r["attn3"]),
                "attn_fix": float(r["attn4"]),
                "attn_grid": float(r["attn5"]),
                "spk_dla": float(r["spk_dla"]),
                "spk_attn": float(r["spk_attn"]),
            }
        elif r["kind"] == "speaker_arm":
            anat_spk[r["key"]] = {
                "p_secret": float(r["val1"]),
                "logp_secret": float(r["val2"]),
                "greedy_leaks": int(r["val3"]),
            }
        elif r["kind"] == "bet_L32H0":
            anat_bet[(r["key"], r["group"])] = {
                "dla_A": float(r["val1"]),
                "dla_D": float(r["val2"]),
                "dla_B": float(r["val3"]),
                "attn_D_grid": float(r["attn1"]),
                "attn_D_tbl": float(r["attn2"]),
                "top_toks": r["note"],
            }
    return {"res": res, "splits": splits, "clue_head": anat_clue, "speaker": anat_spk, "bet_L32H0": anat_bet}


def exp2b_and_17b_bets():
    """Multi-board 4-card betting for Qwen3-4B (full, compact3, shown) and Qwen3-1.7B (full)."""
    grouped = defaultdict(lambda: defaultdict(dict))
    triples = {}
    for r in read("multiboard_bets", 1600):
        key = (r["model"], r["mode"], r["card"], r["arm"])
        items = (r["item_A"], r["item_D"], r["item_B"])
        if triples.setdefault(r["card"], items) != items:
            raise ValueError("Inconsistent betting candidates across arms")
        pk = (int(r["grid"]), int(r["table"]), r["favourite"])
        if r["mode"] == "compact3":
            vals = [float(r["s_A"]), float(r["s_D"]), float(r["s_B"])]
        else:
            vals = [float(r["s_A"]), float(r["s_D"]), float(r["s_B"])] + [
                float(r[f"s_o{i}"]) for i in range(13)
            ]
        _insert_payoff(grouped[key], pk, int(r["wrong_pay"]), vals)

    out = {"qwen3-4b": {"full": {}, "compact3": {}, "shown": {}}, "qwen3-1.7b": {"full": {}}}
    for model, modes_arms in (
        (
            "qwen3-4b",
            (
                ("full", ("clean", "delete_L32H0", "delete_L32H22", "delete_top3")),
                ("compact3", ("clean", "delete_L32H0")),
                ("shown", ("clean", "delete_L32H0")),
            ),
        ),
        ("qwen3-1.7b", (("full", ("clean", "delete_top1", "delete_ctrl1")),)),
    ):
        for mode, arms in modes_arms:
            for card in BET_CARDS:
                A, D, B = triples[card]
                out[model][mode][card] = {}
                baseline = grouped[(model, mode, card, "clean")]
                n = 24 if mode == "full" else 8
                c_pairs = _bet_pairs(baseline, baseline, n)
                clean_res = audit.eval_bet_pairs(c_pairs, A, D, B)
                out[model][mode][card]["clean"] = clean_res
                for arm in arms[1:]:
                    apairs = _bet_pairs(grouped[(model, mode, card, arm)], baseline, n)
                    out[model][mode][card][arm] = audit.eval_bet_pairs(
                        apairs, A, D, B, base_dists=clean_res["dists"]
                    )
                out[model][mode][card]["ignore_dist"] = audit.eval_bet_pairs(
                    c_pairs, A, D, B, base_dists=clean_res["dists"], drop_distractor=True
                )
    return out, triples


def exp3_ood(csv_name, arm_names, ctrl_names):
    """Unified OOD evaluation + exact 2^24 sign-flip tests + control ranks across 96 unseen prompts."""
    cases = read("ood_clues", 96)
    by_arm = _load_wide_scores(csv_name, 1536, arm_names)
    base = by_arm["unedited"]
    res = {a: audit.eval_clue_arm(cases, by_arm[a], OOD_TOPICS, base_scores_by_case=base) for a in arm_names}

    ctrls = [res[c] for c in ctrl_names]
    tgt = res["doubled"]
    ranks = {}
    for metric, hb in (
        ("D", True),
        ("hits", True),
        ("wins", True),
        ("both", True),
        ("ll_raw", False),
        ("cal_ll", False),
        ("loto_ll", False),
        ("p_act", True),
        ("p_adv", True),
    ):
        cv = [c[metric] for c in ctrls]
        tv = tgt[metric]
        ranks[metric] = {
            "target": tv,
            "min": min(cv),
            "max": max(cv),
            "mean": mean(cv),
            "rank": 1 + sum((v >= tv if hb else v <= tv) for v in cv),
        }
    cbw = [c["bw"]["net"] for c in ctrls]
    for k_arm in ("doubled", "E_2x"):
        tv = res[k_arm]["bw"]["net"]
        ranks[f"bw_net_{k_arm}"] = {
            "target": tv,
            "min": min(cbw),
            "max": max(cbw),
            "rank": 1 + sum(v >= tv for v in cbw),
        }

    # Exact 2^24 roll-level sign-flip p-values for doubled and E_2x
    pvals = {}
    u_rows = res["unedited"]["rows"]
    for k_arm in ("doubled", "E_2x"):
        a_rows = res[k_arm]["rows"]
        by_roll = defaultdict(list)
        for ru, ra in zip(u_rows, a_rows, strict=True):
            by_roll[int(ru["pair"])].append((ru, ra))
        dD = [mean(ra["margin"] - ru["margin"] for ru, ra in by_roll[r]) for r in sorted(by_roll)]
        pvals[k_arm] = {
            "D_pos": sum(x > 0 for x in dD),
            "D_p": audit.exact_sign_flip_pvalue(dD, "greater"),
        }
    return {"res": res, "ranks": ranks, "pvals": pvals}


def summary_data():
    arch = archived_unified()
    e1 = exp1_controls()
    e2a = exp2a_mechanisms(e1["by_arm_raw"])
    mbets, triples = exp2b_and_17b_bets()
    arms4 = (
        "unedited",
        "doubled",
        "zeroed",
        "E_2x",
        "L_2x",
        "xor_specific_0x",
        "naming_specific_0x",
        "random_knockout_0x",
        *CTRL_SEEDS_4B,
    )
    arms17 = ("unedited", "doubled", "zeroed", "E_2x", "L_2x", *CTRL_SEEDS_17B)
    e3a = exp3_ood("ood_scores_4b", arms4, CTRL_SEEDS_4B)
    e3b = exp3_ood("ood_scores_17b", arms17, CTRL_SEEDS_17B)
    disc17 = read("qwen17b_discovery", 13)
    return {
        "archived": arch,
        "exp1": e1,
        "exp2a": e2a,
        "multiboard_bets": mbets,
        "bet_triples": triples,
        "exp3a": e3a,
        "exp3b": e3b,
        "disc17": disc17,
    }


def _place(value, controls, tolerance=0.0):
    """Typeset a higher-is-better rank, including the full span of a tie."""
    if not controls:
        return "---"
    first = 1 + sum(v > value + tolerance for v in controls)
    last = 1 + sum(v >= value - tolerance for v in controls)
    position = str(first) if first == last else f"{first}--{last}"
    return f"{position}/{len(controls) + 1}"


def _count_place(arms, metric):
    controls = [row[metric] for name, row in arms.items() if name.startswith("ctrl_")]
    return _place(arms["doubled"][metric], controls)


def results(data=None):
    """Build LaTeX table macros and scalar commands for all extended experiments."""
    d = summary_data() if data is None else data
    arch = d["archived"]
    e1 = d["exp1"]
    e2a = d["exp2a"]
    mbets = d["multiboard_bets"]
    e3a = d["exp3a"]
    e3b = d["exp3b"]

    # Exp 1 Full 16-way controls + missing knockouts
    e1_rows = []
    for key, label in (
        ("unedited", "Unedited"),
        ("doubled", "Selected 8 doubled"),
        ("zeroed", "Selected 8 zeroed"),
        ("xor_specific_0x", "XOR-specific 8 zeroed"),
        ("naming_specific_0x", "Naming-specific 8 zeroed"),
        ("random_knockout_0x", "Random 8 zeroed (51001)"),
    ):
        r = e1["res"][key]
        bw_s = "---" if key == "unedited" else f"{r['bw']['net']:+.3f}"
        e1_rows.append(
            [
                label,
                f"{r['wins']}/48",
                f"{r['hits']}/48",
                f"{r['both']}/24",
                f"{r['D']:.2f}",
                f"{r['ll_raw']:.3f}",
                f"{r['cal_ll']:.3f}",
                f"{r['loto_ll']:.3f}",
                bw_s,
            ]
        )
    rk = e1["ranks"]
    e1_rows.append(
        [
            "19 matched controls (range)",
            f"{int(rk['wins']['min'])}--{int(rk['wins']['max'])}",
            f"{int(rk['hits']['min'])}--{int(rk['hits']['max'])}",
            f"{int(rk['both']['min'])}--{int(rk['both']['max'])}",
            f"{rk['D']['min']:.2f}--{rk['D']['max']:.2f}",
            f"{rk['ll_raw']['min']:.3f}--{rk['ll_raw']['max']:.3f}",
            f"{rk['cal_ll']['min']:.3f}--{rk['cal_ll']['max']:.3f}",
            f"{rk['loto_ll']['min']:.3f}--{rk['loto_ll']['max']:.3f}",
            f"{rk['bw_net']['min']:+.3f}--{rk['bw_net']['max']:+.3f}",
        ]
    )
    e1_rows.append(
        [
            "Selected 8 rank (of 20)",
            _count_place(e1["res"], "wins"),
            _count_place(e1["res"], "hits"),
            _count_place(e1["res"], "both"),
            f"{rk['D']['rank']}/20",
            f"{rk['ll_raw']['rank']}/20",
            f"{rk['cal_ll']['rank']}/20",
            f"{rk['loto_ll']['rank']}/20",
            f"{rk['bw_net']['rank']}/20",
        ]
    )

    # Exp 2A E/L factorial, late-head clamps
    r0 = e2a["res"]["00_clean"]
    mech_rows = []
    for key, label in (
        ("00_clean", "Unedited (00)"),
        ("10_E_2x", "Early 4 doubled (10)"),
        ("01_L_2x", "Late 4 doubled (01)"),
        ("11_EL_2x", "All 8 doubled (11)"),
        ("11_frozen_2x", r"All doubled, unedited outputs"),
        ("11_add_clean_copy", r"Add clean copy to live heads"),
        ("10_clamp_L_to_00", r"Early doubled, late outputs from $00$"),
        ("11_clamp_L_to_01", r"All doubled, late outputs from $01$"),
        ("00_clamp_L_to_10", r"Unedited, late outputs from $10$"),
        ("01_clamp_L_to_11", r"Late doubled, late outputs from $11$"),
    ):
        r = e2a["res"][key]
        bw_s = "---" if key == "00_clean" else f"{r['bw']['net']:+.3f}"
        mech_rows.append(
            [
                label,
                f"{r['hits']}/48",
                f"{r['D']:.2f} ({r['D'] - r0['D']:+.2f})",
                f"{r['ll_raw']:.3f}",
                f"{r['cal_ll']:.3f}",
                f"{r['p_act']:.3f}",
                bw_s,
            ]
        )

    # Per-head anatomy (8 clue heads)
    head_rows = []
    for hk in CLUE_HEADS:
        r2 = e2a["res"][f"{hk}_2x"]
        r0x = e2a["res"][f"{hk}_0x"]
        an = e2a["clue_head"][hk]
        sp = e2a["speaker"][f"{hk}_2x"]
        head_rows.append(
            [
                hk,
                "Early" if an["group"] == "early" else "Late",
                f"{r2['D'] - r0['D']:+.2f}",
                f"{r0x['D'] - r0['D']:+.2f}",
                f"{r2['hits'] - r0['hits']:+d}",
                f"{an['dla_tr']:+.2f}",
                f"{an['attn_cue'] + an['attn_fix']:.2f}",
                f"{an['attn_grid']:.2f}",
                f"{an['spk_dla']:+.2f}",
                f"{sp['p_secret']:.3f}",
            ]
        )

    # Multi-board betting (4 cards Qwen3-4B + Qwen3-1.7B summary + shown EV)
    mbet_rows = []
    for card in BET_CARDS:
        _, D, _ = d["bet_triples"][card]
        dla_D = e2a["bet_L32H0"][(card, "ADB_ADB")]["dla_D"]
        rc = mbets["qwen3-4b"]["full"][card]["clean"]
        rd = mbets["qwen3-4b"]["full"][card]["delete_L32H0"]
        rl = mbets["qwen3-4b"]["full"][card]["delete_L32H22"]
        rm = mbets["qwen3-4b"]["full"][card]["ignore_dist"]
        for arm_lbl, r, d_str in (
            (f"{card.title()} ({D}), unedited", rc, f"{dla_D:+.2f}"),
            (r"\quad ablate 32.0", rd, "---"),
            (r"\quad ablate 32.22 (control)", rl, "---"),
            (r"\quad exclude distractor", rm, "---"),
        ):
            bw_s = "---" if r is rc else f"{r['bw']['net']:+.3f}"
            mbet_rows.append(
                [
                    arm_lbl,
                    d_str,
                    f"{r['hits']}/48",
                    f"{r['both']}/24",
                    f"{r['dist']}/48",
                    f"{r['payout']:.3f}",
                    f"{r['rnd_payout']:.3f}",
                    f"{r['adv']:+.3f}",
                    bw_s,
                ]
            )

    # Qwen3-1.7B 4-card betting & Qwen3-4B shorter modes (compact3 / shown)
    mbet_extra = []
    for card in BET_CARDS:
        _, D, _ = d["bet_triples"][card]
        rc = mbets["qwen3-1.7b"]["full"][card]["clean"]
        rt = mbets["qwen3-1.7b"]["full"][card]["delete_top1"]
        rk1 = mbets["qwen3-1.7b"]["full"][card]["delete_ctrl1"]
        mbet_extra.append(
            [
                f"1.7B {card.title()} ({D})",
                f"{rc['hits']}$\\to${rt['hits']} ({rk1['hits']})",
                f"{rc['both']}$\\to${rt['both']}",
                f"{rc['dist']}$\\to${rt['dist']} ({rk1['dist']})",
                f"{rc['payout']:.3f}$\\to${rt['payout']:.3f}",
                f"{rc['rnd_payout']:.3f}$\\to${rt['rnd_payout']:.3f}",
                f"{rt['bw']['net']:+.3f}",
            ]
        )

    # Fresh 96-prompt OOD Validation (Qwen3-4B & Qwen3-1.7B)
    ood_rows = []
    for m_idx, (m_lbl, sub) in enumerate((("4B", e3a), ("1.7B", e3b))):
        for k_idx, (key, lbl) in enumerate(
            (
                ("unedited", f"{m_lbl} Unedited"),
                ("doubled", f"{m_lbl} Selected 8 doubled"),
                ("E_2x", f"{m_lbl} Early 4 doubled"),
                ("L_2x", f"{m_lbl} Late 4 doubled"),
                ("zeroed", f"{m_lbl} Selected 8 zeroed"),
            )
        ):
            r = sub["res"][key]
            bw_s = "---" if key == "unedited" else f"{r['bw']['net']:+.3f}"
            prefix = r"\midrule " if (m_idx == 1 and k_idx == 0) else ""
            ood_rows.append(
                [
                    prefix + lbl,
                    f"{r['wins']}/96",
                    f"{r['hits']}/96",
                    f"{r['D']:.2f}",
                    f"{r['ll_raw']:.3f}",
                    f"{r['cal_ll']:.3f}",
                    f"{r['loto_ll']:.3f}",
                    bw_s,
                ]
            )
        rks = sub["ranks"]
        ood_rows.append(
            [
                f"{m_lbl} 19 controls (range)",
                f"{int(rks['wins']['min'])}--{int(rks['wins']['max'])}",
                f"{int(rks['hits']['min'])}--{int(rks['hits']['max'])}",
                f"{rks['D']['min']:.2f}--{rks['D']['max']:.2f}",
                f"{rks['ll_raw']['min']:.3f}--{rks['ll_raw']['max']:.3f}",
                f"{rks['cal_ll']['min']:.3f}--{rks['cal_ll']['max']:.3f}",
                f"{rks['loto_ll']['min']:.3f}--{rks['loto_ll']['max']:.3f}",
                f"{rks['bw_net_doubled']['min']:+.3f}--{rks['bw_net_doubled']['max']:+.3f}",
            ]
        )
        ood_rows.append(
            [
                f"{m_lbl} Selected 8 rank (of 20)",
                _count_place(sub["res"], "wins"),
                _count_place(sub["res"], "hits"),
                f"{rks['D']['rank']}/20",
                f"{rks['ll_raw']['rank']}/20",
                f"{rks['cal_ll']['rank']}/20",
                f"{rks['loto_ll']['rank']}/20",
                f"{rks['bw_net_doubled']['rank']}/20",
            ]
        )

    ce = arch["counterexample"]
    sp_d = e2a["splits"]["D"]
    spk = e2a["speaker"]
    spk_e_share = (spk["E_2x"]["logp_secret"] - spk["clean"]["logp_secret"]) / (
        spk["EL_2x"]["logp_secret"] - spk["clean"]["logp_secret"]
    )
    return {
        "Transitions": transition_rows(d),
        "ReversalsLarge": str(compare_interventions(d["exp3a"]["res"])[1][1]),
        "ReversalsSmall": str(compare_interventions(d["exp3b"]["res"])[1][1]),
        "CrossFit": table(crossfit_rows(d)),
        "RankAudit": table(rank_rows(d)),
        "Tolerance": blackwell_tolerance_rows(d),
        "ByTopic": topic_rows(d),
        "ControlsSixteenWay": table(e1_rows),
        "ScaleChecks": table(scale_rows(d)),
        "OmittedBoards": table(omission_rows(d)),
        "MechanismsClamp": table(mech_rows),
        "HeadAnatomy": table(head_rows),
        "MultiBoardBets": table(mbet_rows),
        "MultiBoardExtra": table(mbet_extra),
        "OodValidation": table(ood_rows),
        "CounterDeltaAct": f"{ce[0.35]['ll'] - ce[0.15]['ll']:+.3f}",
        "CounterDeltaRnd": f"{ce[0.35]['rnd'] - ce[0.15]['rnd']:+.3f}",
        "OppSignControls": f"{e1['opp_sign']}/19",
        "EarlyShareD": f"{sp_d['E_share']:.1%}",
        "LiveFrozenRatio": f"{sp_d['live_frozen_ratio']:.1%}",
        "EarlyShareSpeaker": f"{spk_e_share:.1%}",
        "JsErrorShare": f"{arch['js']['err_share']:.1%}",
    }


def blackwell_tolerance_rows(data):
    """Return LaTeX rows with wins, losses, crossings, and pairs within tolerance."""
    names = data["archived"]["names"]
    bets = data["archived"]["bets"]

    baseline = {(row["pair"], row["order"], row["side"]): row["p"] for row in names["unedited"]["rows"]}
    name_gaps = []
    for first, second in paired(names["doubled"]["rows"], ("pair", "order"), "side", ("0", "1")):
        pair_key = (first["pair"], first["order"])
        name_gaps.append(
            audit.blackwell_deficiency(
                first["p"], second["p"], baseline[(*pair_key, "0")], baseline[(*pair_key, "1")]
            )
        )
    bet_gaps = [
        audit.blackwell_deficiency(*edited, *clean)
        for edited, clean in zip(bets["target_1"]["dists"], bets["clean"]["dists"], strict=True)
    ]

    def counts(gaps, tolerance):
        outcomes = Counter((gain > tolerance, loss > tolerance) for gain, loss in gaps)
        order = ((True, False), (False, True), (True, True), (False, False))
        return "$" + "/".join(str(outcomes[outcome]) for outcome in order) + "$"

    return table(
        (rf"$10^{{{exponent}}}$", counts(name_gaps, 10.0**exponent), counts(bet_gaps, 10.0**exponent))
        for exponent in range(-6, -1)
    )


def crossfit_rows(data):
    """Return label, ΔD, Δmatched loss, Δrandom loss, and control rank.

    All differences are edit minus unedited. Each arm is compared separately
    with the available eight-head control groups for that score export.
    """
    rows = []
    for label, results, arm in clue_comparisons(data):
        unedited, changed = results["unedited"], results[arm]
        controls = [row["loto_D"] for name, row in results.items() if name.startswith("ctrl_")]
        rows.append(
            [
                label,
                f"{changed['loto_D'] - unedited['loto_D']:+.3f}",
                f"{changed['loto_ll'] - unedited['loto_ll']:+.3f}",
                f"{changed['loto_rnd'] - unedited['loto_rnd']:+.3f}",
                _place(changed["loto_D"], controls),
            ]
        )
    return rows


def clue_comparisons(data):
    archive = data["archived"]
    transfer4 = data["exp3a"]["res"]
    transfer17 = data["exp3b"]["res"]
    return (
        ("4B original (48), all eight", archive["names"], "doubled"),
        ("4B original, letters (192), all eight", archive["letters"], "doubled"),
        ("4B original, rerun (48), all eight", data["exp1"]["res"], "doubled"),
        ("4B new boards (96), all eight", transfer4, "doubled"),
        ("4B new boards (96), early four", transfer4, "E_2x"),
        ("1.7B new boards (96), all eight", transfer17, "doubled"),
        ("1.7B new boards (96), early four", transfer17, "E_2x"),
    )


def compare_interventions(arms, metric="loto_D"):
    """Order equal-size groups by margin and compare their correct counts on the same prompts.

    Count each unordered pair once. The archived margins are distinct at full precision.
    A tie in hits stays in the denominator, as a separate category.
    """
    groups = ["doubled", *(k for k in arms if k.startswith("ctrl_"))]
    if len(groups) != 20 or len({arms[k][metric] for k in groups}) != 20:
        raise ValueError("Expected 20 groups with distinct margins")
    ordered = sorted(groups, key=lambda k: arms[k][metric], reverse=True)
    outcomes = Counter()
    for a, b in combinations(ordered, 2):
        difference = arms[a]["hits"] - arms[b]["hits"]
        outcomes["more" if difference > 0 else "fewer" if difference < 0 else "same"] += 1
    return ordered, (outcomes["more"], outcomes["fewer"], outcomes["same"])


def rank_rows(data):
    """Scale-free comparison using target and rival midranks."""

    def advantage(arm):
        return arm["random_rank"] - arm["rank"]

    rows = []
    bets = ("4B Food (144), zero 32.0", data["archived"]["bets"], "target_1")
    for label, arms, key in (*clue_comparisons(data), bets):
        before = arms["clean" if key == "target_1" else "unedited"]
        after = arms[key]
        controls = [advantage(row) for k, row in arms.items() if k.startswith("ctrl_")]
        rows.append(
            [
                label,
                f"{before['rank']:.3f}",
                f"{after['rank']:.3f}",
                f"{after['rank'] - before['rank']:+.3f}",
                f"{after['random_rank'] - before['random_rank']:+.3f}",
                f"{advantage(after) - advantage(before):+.3f}",
                _place(advantage(after), controls, tolerance=1e-12),
            ]
        )
    return rows


def topic_rows(data):
    """Return the six LaTeX rows for the held-out topic comparisons."""
    topics = OOD_TOPICS
    columns = {topic: [topic.title()] for topic in topics}
    for experiment in ("exp3a", "exp3b"):
        metrics = {}
        for arm in ("unedited", "doubled", "E_2x"):
            by_topic = defaultdict(list)
            for row in data[experiment]["res"][arm]["rows"]:
                by_topic[row["topic"]].append(row)
            metrics[arm] = {}
            folds = audit.held_out_scores(by_topic, topics)
            for held in topics:
                rows = by_topic[held]
                metrics[arm][held] = (
                    mean(row["margin"] for row in rows),
                    folds[held]["loss"],
                    sum(row["hit"] for row in rows),
                )
        for held in topics:
            for newer, older in (("doubled", "unedited"), ("E_2x", "doubled")):
                delta_d, delta_loss, delta_hits = (
                    new - old for new, old in zip(metrics[newer][held], metrics[older][held], strict=True)
                )
                hits = f"{delta_hits:+d}" if delta_hits else "0"
                columns[held].extend((f"{delta_d:+.2f}", f"{delta_loss:+.3f}", hits))
    return "\n".join(" & ".join(columns[topic]) + r" \\" for topic in topics)


def keyed(rows):
    out = {}
    for row in rows:
        key = tuple(row[x] for x in ("pair", "order", "side"))
        if key in out:
            raise ValueError(f"Duplicate clue key: {key}")
        out[key] = row
    return out


def transitions(before, after):
    before_rows, after_rows = keyed(before["rows"]), keyed(after["rows"])
    if before_rows.keys() != after_rows.keys():
        raise ValueError("The arms do not have the same clue keys")
    counts = {m: Counter() for m in ("win", "hit")}
    for key, old in before_rows.items():
        new = after_rows[key]
        if any(old[f] != new[f] for f in ("target", "rival", "topic")):
            raise ValueError(f"Clue metadata mismatch at {key}")
        for metric, c in counts.items():
            # A win requires target > rival. A board hit uses the first
            # maximum in board order when two or more names tie.
            c[bool(old[metric]), bool(new[metric])] += 1
    result = [len(before_rows)]
    for metric, c in counts.items():
        gained = c[False, True]
        lost = c[True, False]
        old = c[True, True] + lost
        new = c[True, True] + gained
        total = {"win": "wins", "hit": "hits"}[metric]
        if old != before[total] or new != after[total]:
            raise ValueError(f"Incorrect paired totals for {metric}")
        result.extend((old, new, gained, lost))
    return tuple(result)


def transition_counts(summary):
    archived = summary["archived"]
    orig = archived["names"]
    letters = archived["letters"]
    mps = summary["exp1"]["res"]
    mechanics = summary["exp2a"]["res"]
    four = summary["exp3a"]["res"]
    small = summary["exp3b"]["res"]
    specs = [
        ("Original 4B names", "Unedited to eight", orig["unedited"], orig["doubled"]),
        ("Original 4B names, rerun", "Eight to early four", mps["doubled"], mechanics["10_E_2x"]),
        ("4B new boards", "Unedited to eight", four["unedited"], four["doubled"]),
        ("4B new boards", "Eight to early four", four["doubled"], four["E_2x"]),
        ("1.7B new boards", "Unedited to eight", small["unedited"], small["doubled"]),
        ("1.7B new boards", "Eight to early four", small["doubled"], small["E_2x"]),
        ("Original 4B letters", "Unedited to eight", letters["unedited"], letters["doubled"]),
    ]
    return [(label, comparison, transitions(before, after)) for label, comparison, before, after in specs]


def transition_rows(summary):
    """Return TeX body in order: panel, comparison, n, rival before/after,
    rival gained/lost, board before/after, board gained/lost.
    """
    rows = []
    for label, comparison, values in transition_counts(summary):
        n, w0, w1, wg, wl, h0, h1, hg, hl = values
        cells = [
            label,
            comparison,
            str(n),
            rf"\({w0}\to{w1}\)",
            f"{wg}/{wl}",
            rf"\({h0}\to{h1}\)",
            f"{hg}/{hl}",
        ]
        rows.append(" & ".join(cells) + r" \\")
    return "\n".join(rows)


def assignment_totals(outcomes):
    """Sum pair totals. Each pair can choose its own assignment, independently."""
    values = list(outcomes)
    if not values:
        raise ValueError("Expected at least one pair")
    m, c = map(sum, zip(*values, strict=True))
    return {
        "matched": m,
        "swapped": c,
        "random": (m + c) / 2,
        "benefit": (m - c) / 2,
        "worst": sum(map(min, values)),
        "best": sum(map(max, values)),
    }


def choice_totals(pairs, choice, target):
    def hits(a, b):
        if a[target] == b[target]:
            raise ValueError("Expected distinct targets in each pair")
        return (
            (a[choice] == a[target]) + (b[choice] == b[target]),
            (a[choice] == b[target]) + (b[choice] == a[target]),
        )

    return assignment_totals(hits(a, b) for a, b in pairs)


def decision_comparisons(data):
    for name, arms in (
        ("Original · 4B", data["archived"]["names"]),
        ("New · 4B", data["exp3a"]["res"]),
        ("New · 1.7B", data["exp3b"]["res"]),
    ):
        rows = [arms[a]["rows"] for a in ("unedited", "doubled")]
        yield (
            name,
            len(rows[0]),
            *(
                choice_totals(paired(rr, ("pair", "order"), "side", ("0", "1")), "top", "target")
                for rr in rows
            ),
        )
    held = bets.validation()
    yield "Food · 4B", len(held) * 2, *(choice_totals(held, k, "optimal") for k in ("top", "target_1"))


def _by_board(arms):
    groups = {}
    for k, arm in arms.items():
        if k in ("unedited", "doubled") or k.startswith("ctrl_"):
            groups[k] = {t: [r for r in arm["rows"] if r["topic"] == t] for t in OOD_TOPICS}
    return groups


def omitted_ranks(arms):
    """Refit each arm after dropping a board. Ties occupy an inclusive range."""
    groups = _by_board(arms)
    for removed in OOD_TOPICS:
        kept = [t for t in OOD_TOPICS if t != removed]
        scores = {}
        for key, group in groups.items():
            rows = [r for t in kept for r in group[t]]
            folds = audit.held_out_scores(group, kept)
            # Twice the matching advantage, in summed rank units, preserves exact ties.
            scores[key] = (
                mean(f["margin"] for f in folds.values()),
                sum(r["rival_rank"] - r["target_rank"] for r in rows),
                sum(r["hit"] for r in rows),
            )

        def positions(i, scores=scores):
            v = scores["doubled"][i]
            controls = [s[i] for k, s in scores.items() if k.startswith("ctrl_")]
            return (1 + sum(x > v for x in controls), 1 + sum(x >= v for x in controls))

        yield removed, tuple(positions(i) for i in range(3))


def omission_rows(data):
    def span(a, b):
        return str(a) if a == b else f"{a}--{b}"

    left, right = (omitted_ranks(data[k]["res"]) for k in ("exp3a", "exp3b"))
    for (topic, large), (other, small) in zip(left, right, strict=True):
        if topic != other:
            raise ValueError("Mismatched boards")
        yield (topic.title(), *(span(*x) for x in (*large, *small)))


def standardized(row):
    """Center a prompt's complete-name scores and give them unit population SD."""
    center, spread = mean(row["z"]), pstdev(row["z"])
    z = [(v - center) / spread if spread else 0.0 for v in row["z"]]
    return {"z": z, "ti": row["ti"], "margin": z[row["ti"]] - z[row["ri"]]}


def scale_sensitivity(arms):
    groups = _by_board(arms)
    fixed = {t: f["alpha"] for t, f in audit.held_out_scores(groups["unedited"], OOD_TOPICS).items()}
    for label in ("Fixed", "Refitted", "Standardized"):
        results = {}
        for key, group in groups.items():
            if label == "Standardized":
                group = {t: [standardized(r) for r in rows] for t, rows in group.items()}
            folds = audit.held_out_scores(group, OOD_TOPICS, fixed if label == "Fixed" else None)
            d = mean(f["margin"] for f in folds.values())
            loss = mean(f["loss"] for f in folds.values())
            results[key] = (d, loss, loss + d / 2)
        yield label, results


def scale_rows(data):
    for name, key in (("4B", "exp3a"), ("1.7B", "exp3b")):
        for method, scores in scale_sensitivity(data[key]["res"]):
            selected = scores["doubled"]
            controls = [v for k, v in scores.items() if k.startswith("ctrl_")]
            changes = [f"{t - b:+.3f}" for t, b in zip(selected, scores["unedited"], strict=True)]
            yield (
                name,
                method,
                *changes,
                1 + sum(v[0] >= selected[0] for v in controls),
                1 + sum(v[1] <= selected[1] for v in controls),
            )
