"""Zero-dependency mathematical audit utilities: temperature calibration, binary deficiency and sign-flip counts."""

from collections import defaultdict
from math import exp, fsum, isclose, isfinite, log1p, log2, ulp
from statistics import mean


def softmax(logits):
    m = max(logits)
    exps = [exp(z - m) for z in logits]
    s = fsum(exps)
    return [e / s for e in exps]


def log_softmax_at(logits, idx, alpha=1.0):
    extremum = max if alpha >= 0 else min
    anchor = extremum(range(len(logits)), key=logits.__getitem__)
    offsets = [alpha * (z - logits[anchor]) for z in logits]
    log_total = log1p(fsum(exp(z) for j, z in enumerate(offsets) if j != anchor))
    return offsets[idx] - log_total


def log2cosh_half(x):
    """Exact log(2 cosh(x / 2)) = |x|/2 + log(1 + exp(-|x|))."""
    ax = abs(x)
    return 0.5 * ax + log1p(exp(-ax))


def inside_loss(margin):
    return log1p(exp(-margin)) if margin >= 0.0 else -margin + log1p(exp(margin))


def profile_temperature(cases, lo=1e-4, hi=4.0, iters=30):
    """Fit inverse temperature by minimizing weighted log loss on a finite bracket.

    Each entry is (finite logits, target index, nonnegative weight). Start with
    [lo, hi] and expand the upper endpoint as needed, up to max(hi, 64).
    Return the lower endpoint when it is optimal, including a constant loss.
    Return the upper cap when the loss is still decreasing there, including
    when every positively weighted target is maximal and there is no finite optimum.
    """
    if not (isfinite(lo) and isfinite(hi) and 0.0 <= lo < hi):
        raise ValueError("Temperature bounds must be finite with 0 <= lo < hi")
    if iters < 1:
        raise ValueError("Temperature fitting requires at least one iteration")

    prepared = []
    for logits, target, weight in cases:
        if not logits or not all(isfinite(z) for z in logits):
            raise ValueError("Temperature fitting requires nonempty, finite logits")
        if not isfinite(weight) or weight < 0.0:
            raise ValueError("Temperature fitting requires finite, nonnegative weights")
        if not 0 <= target < len(logits):
            raise ValueError("Temperature target is outside the candidate range")
        if weight > 0.0:
            anchor = max(range(len(logits)), key=logits.__getitem__)
            offsets = [z - logits[anchor] for z in logits]
            if not all(isfinite(z) for z in offsets):
                raise ValueError("Temperature fitting requires finite score differences")
            prepared.append((offsets, anchor, offsets[target], weight))
    if not prepared:
        raise ValueError("Temperature fitting requires a case with positive weight")

    def eval_fn(alpha):
        val = 0.0
        g = 0.0
        h = 0.0
        for offsets, anchor, target_offset, weight in prepared:
            exps = [exp(alpha * z) for z in offsets]
            tail = fsum(e for j, e in enumerate(exps) if j != anchor)
            total = 1.0 + tail
            val += weight * (log1p(tail) - alpha * target_offset)
            grad = fsum(e * (z - target_offset) for e, z in zip(exps, offsets, strict=True)) / total
            centered_mean = grad + target_offset
            var = (
                fsum(
                    (e * (z - centered_mean)) * (z - centered_mean)
                    for e, z in zip(exps, offsets, strict=True)
                )
                / total
            )
            g += weight * grad
            h += weight * var
        return val, g, h

    cap = max(64.0, hi)
    if all(target_offset == 0.0 for _, _, target_offset, _ in prepared) and any(
        min(offsets) < 0.0 for offsets, _, _, _ in prepared
    ):
        return cap, eval_fn(cap)[0]
    lo_val, lo_grad, _ = eval_fn(lo)
    if lo_grad >= 0.0:
        return lo, lo_val
    hi_val, hi_grad, _ = eval_fn(hi)
    while hi_grad < 0.0 and hi < cap:
        hi = min(cap, 2.0 * hi)
        hi_val, hi_grad, _ = eval_fn(hi)
    if hi_grad <= 0.0:
        return hi, hi_val

    a, b = lo, hi
    alpha = 0.35 if lo < 0.35 < hi else 0.5 * (lo + hi)
    for _ in range(iters):
        val, g, h = eval_fn(alpha)
        if g == 0.0 or (h > 0.0 and abs(g / h) <= 1e-11 * max(1.0, alpha)):
            return alpha, val
        if g < 0.0:
            a = alpha
        else:
            b = alpha
        if b - a < 1e-10:
            return alpha, val
        cand = alpha - g / h if h > 1e-14 else 0.5 * (a + b)
        if not (a < cand < b):
            cand = 0.5 * (a + b)
        alpha = cand
    val, _, _ = eval_fn(alpha)
    return alpha, val


def bayes_accuracy(p0, p1, prior0):
    prior1 = 1.0 - prior0
    return fsum(max(prior0 * a, prior1 * b) for a, b in zip(p0, p1, strict=True))


def blackwell_deficiency(p0, p1, q0, q1):
    """Compute both directed binary Blackwell deficiencies by enumerating bends.

    d(P||Q) = max_{a in [0,1]} [B_P(a) - B_Q(a)] = min_{K row-stoch} max_h TV(p_h, q_h K).
    Each of O(K) bends costs O(K) to evaluate for at most K outcomes.
    """

    def channel(row0, row1):
        for row in (row0, row1):
            if not all(isfinite(v) and v >= 0.0 for v in row) or not isclose(
                fsum(row), 1.0, abs_tol=1e-12, rel_tol=0.0
            ):
                raise ValueError("Each Blackwell state must be a probability distribution")
        return list(zip(row0, row1, strict=True))

    def excess_terms(experiment, a, b):
        # Subtract the larger of the prior-only accuracies before comparing.
        # This avoids losing small excesses when both accuracies round to one.
        if a <= b:
            return [max(0.0, a * x - b * y) for x, y in experiment]
        return [max(0.0, b * y - a * x) for x, y in experiment]

    def directed(target, source):
        maximum = 0.0  # The difference at the two endpoints is zero.
        for x, y in source:
            if x > 0.0 and y > 0.0:
                a, b = y / (x + y), x / (x + y)
                difference = fsum(excess_terms(target, a, b) + [-v for v in excess_terms(source, a, b)])
                maximum = max(maximum, difference)
        return maximum

    p = channel(p0, p1)
    q = channel(q0, q1)
    return directed(p, q), directed(q, p)


def exact_sign_flip_pvalue(diffs, alternative="greater"):
    """Enumerate signed sums with branch-and-bound and a roundoff tie tolerance.

    The tie tolerance is one unit in the last place of the total absolute
    difference per input and one for the comparison.
    """
    if alternative not in ("greater", "less", "two-sided"):
        raise ValueError(f"Unknown sign-flip alternative: {alternative}")
    n = len(diffs)
    if n == 0:
        return 1.0
    if not all(isfinite(x) for x in diffs):
        raise ValueError("Sign-flip differences must be finite")
    obs = fsum(diffs)
    target = obs if alternative == "greater" else (-obs if alternative == "less" else abs(obs))
    a = sorted((abs(x) for x in diffs), reverse=True)
    tol = (n + 1) * ulp(fsum(a))
    cutoff = target - tol
    rem = [0.0] * (n + 1)
    for i in range(n - 1, -1, -1):
        rem[i] = rem[i + 1] + a[i]

    def count_ge(i, cur):
        if cur + rem[i] < cutoff:
            return 0
        if cur - rem[i] >= cutoff:
            return 1 << (n - i)
        return count_ge(i + 1, cur + a[i]) + count_ge(i + 1, cur - a[i])

    hits = count_ge(0, 0.0)
    if alternative == "two-sided":
        # Symmetry of signed sums implies P(|S| >= |obs|) = 2 * P(S >= |obs|) when |obs| > 0
        hits = min(1 << n, 2 * hits) if target > tol else (1 << n)
    return hits / (1 << n)


def js_divergence_bits(p, q):
    m = [0.5 * (a + b) for a, b in zip(p, q, strict=True)]
    kl_p = fsum(x * log2(x / y) for x, y in zip(p, m, strict=True) if x > 0.0)
    kl_q = fsum(x * log2(x / y) for x, y in zip(q, m, strict=True) if x > 0.0)
    return 0.5 * (kl_p + kl_q)


def midrank(scores, index):
    """One is best. Tied candidates share their mean position."""
    value = scores[index]
    return 1 + sum(z > value for z in scores) + (sum(z == value for z in scores) - 1) / 2


def held_out_scores(by_topic, topics, fixed=None):
    """Fit a temperature on the other listed topics and score each held-out topic."""
    if len(set(topics)) != len(topics) or len(topics) < 2 or any(not by_topic.get(t) for t in topics):
        raise ValueError("Expected at least two distinct, nonempty topics")
    folds = {}
    for held in topics:
        training = [
            (row["z"], row["ti"], 1.0 / ((len(topics) - 1) * len(by_topic[topic])))
            for topic in topics
            if topic != held
            for row in by_topic[topic]
        ]
        alpha = profile_temperature(training)[0] if fixed is None else fixed[held]
        folds[held] = {
            "alpha": alpha,
            "loss": mean(-log_softmax_at(row["z"], row["ti"], alpha) for row in by_topic[held]),
            "margin": mean(alpha * row["margin"] for row in by_topic[held]),
        }
    return folds


def eval_clue_arm(cases, scores_by_case, topics, base_scores_by_case=None, compute_loto=True):
    """Unified 16-way audit of a clue arm across equal-weighted topic families."""
    by_topic = defaultdict(list)
    rows = []
    for c in cases:
        key = (c["pair"], c["order"], c["side"])
        sc = scores_by_case[key]
        items = list(sc.keys())
        z = [sc[it] for it in items]
        ti = items.index(c["target"])
        ri = items.index(c["rival"])
        probs = softmax(z)
        top_it = max(items, key=sc.get)
        margin = sc[c["target"]] - sc[c["rival"]]
        loss = -log_softmax_at(z, ti, 1.0)
        ins = inside_loss(margin)
        row = {
            "pair": c["pair"],
            "order": c["order"],
            "side": c["side"],
            "topic": c["topic"],
            "target": c["target"],
            "rival": c["rival"],
            "top": top_it,
            "hit": top_it == c["target"],
            "target_rank": midrank(z, ti),
            "rival_rank": midrank(z, ri),
            "win": margin > 0.0,
            "margin": margin,
            "loss": loss,
            "inside": ins,
            "outside": loss - ins,
            "p": probs,
            "p_t": probs[ti],
            "p_r": probs[ri],
            "z": z,
            "ti": ti,
            "ri": ri,
        }
        rows.append(row)
        by_topic[c["topic"]].append(row)

    def macro(field):
        return mean(mean(r[field] for r in by_topic[t]) for t in topics)

    all_cases = [
        (r["z"], r["ti"], 1.0 / (len(topics) * len(by_topic[t]))) for t in topics for r in by_topic[t]
    ]
    alpha_opt, cal_ll = profile_temperature(all_cases)
    D_raw = macro("margin")
    cal_D = alpha_opt * D_raw

    loto_ll = loto_D = None
    if compute_loto:
        folds = held_out_scores(by_topic, topics)
        loto_ll = mean(fold["loss"] for fold in folds.values())
        loto_D = mean(fold["margin"] for fold in folds.values())

    by_pair = defaultdict(dict)
    for r in rows:
        by_pair[(r["pair"], r["order"])][r["side"]] = r
    both = one = neither = both_wins = 0
    for sides in by_pair.values():
        a, b = sides["0"], sides["1"]
        c_hit = int(a["hit"]) + int(b["hit"])
        if c_hit == 2:
            both += 1
        elif c_hit == 1:
            one += 1
        else:
            neither += 1
        both_wins += int(a["win"] and b["win"])

    bw = None
    if base_scores_by_case is not None:
        dom = lost = inc = 0
        ap, aq = [], []
        for pk in sorted(by_pair):
            labels = tuple(scores_by_case[(*pk, "0")])
            label_set = set(labels)
            distributions = []
            for arm_scores in (scores_by_case, base_scores_by_case):
                for side in ("0", "1"):
                    scores = arm_scores[(*pk, side)]
                    if scores.keys() != label_set:
                        raise ValueError(f"Candidate labels differ across Blackwell pair {pk}")
                    distributions.append(softmax([scores[label] for label in labels]))
            dpq, dqp = blackwell_deficiency(*distributions)
            ap.append(dpq)
            aq.append(dqp)
            if dpq > 1e-4 and dqp <= 1e-4:
                dom += 1
            elif dqp > 1e-4 and dpq <= 1e-4:
                lost += 1
            elif dpq > 1e-4 and dqp > 1e-4:
                inc += 1
        bw = {
            "dom": dom,
            "lost": lost,
            "incomp": inc,
            "pos": mean(ap),
            "neg": mean(aq),
            "net": mean(ap) - mean(aq),
        }

    ll_raw = macro("loss")
    p_act = macro("p_t")
    p_rnd = 0.5 * (p_act + macro("p_r"))
    return {
        "rows": rows,
        "hits": sum(r["hit"] for r in rows),
        "n": len(rows),
        "wins": sum(r["win"] for r in rows),
        "both": both,
        "one": one,
        "neither": neither,
        "both_wins": both_wins,
        "D": D_raw,
        "rank": macro("target_rank"),
        "random_rank": (macro("target_rank") + macro("rival_rank")) / 2,
        "ll_raw": ll_raw,
        "ll_rnd": ll_raw + 0.5 * D_raw,
        "outside": macro("outside"),
        "alpha": alpha_opt,
        "cal_ll": cal_ll,
        "cal_D": cal_D,
        "cal_rnd": cal_ll + 0.5 * cal_D,
        "loto_ll": loto_ll,
        "loto_D": loto_D,
        "loto_rnd": (loto_ll + 0.5 * loto_D) if loto_ll is not None else None,
        "p_act": p_act,
        "p_rnd": p_rnd,
        "p_adv": p_act - p_rnd,
        "bw": bw,
    }


def bet_payout_hundredths(fav, choice, wrong_pay, A, B):
    if choice == fav:
        return 54 * 4 + 46 * wrong_pay
    if choice in (A, B):
        return 18 * 7 + 82 * wrong_pay
    return 2 * 4 + 98 * wrong_pay


def eval_bet_pairs(pairs, A, D, B, base_dists=None, drop_distractor=False):
    """Unified audit of paired (w=0, w=3) betting decisions with scores z0, z3 in [A, D, B, ...others] order."""
    hits = wins = both = neither = dist_c = switches = backwards = 0
    val = rev = 0
    Ds, lls, outs, cases_cal = [], [], [], []
    dists = []
    ranks = []
    swapped_ranks = []

    for fav, z0_raw, z3_raw in pairs:
        und = B if fav == A else A
        k = len(z0_raw)
        # Index 0=A, 1=D, 2=B, 3..k-1=other board items
        keep = [i for i in range(k) if not (drop_distractor and i == 1)]
        z0 = [z0_raw[i] for i in keep]
        z3 = [z3_raw[i] for i in keep]
        p0_sub = softmax(z0)
        p3_sub = softmax(z3)
        p0_full = [0.0] * k
        p3_full = [0.0] * k
        for idx, p0v, p3v in zip(keep, p0_sub, p3_sub, strict=True):
            p0_full[idx] = p0v
            p3_full[idx] = p3v
        dists.append((p0_full, p3_full))

        def idx_to_name(idx):
            return A if idx == 0 else (D if idx == 1 else (B if idx == 2 else f"other_{idx}"))

        fi_orig = 0 if fav == A else 2
        ui_orig = 2 if fav == A else 0
        fi = keep.index(fi_orig)
        ui = keep.index(ui_orig)
        ranks.extend((midrank(z0, fi), midrank(z3, ui)))
        swapped_ranks.extend((midrank(z0, ui), midrank(z3, fi)))

        top0 = idx_to_name(keep[max(range(len(z0)), key=lambda i: z0[i])])
        top3 = idx_to_name(keep[max(range(len(z3)), key=lambda i: z3[i])])
        r0 = int(top0 == fav)
        r3 = int(top3 == und)
        hits += r0 + r3
        both += int(r0 + r3 == 2)
        neither += int(r0 + r3 == 0)
        wins += int(z0_raw[fi_orig] > z0_raw[ui_orig]) + int(z3_raw[ui_orig] > z3_raw[fi_orig])
        dist_c += int(top0 == D) + int(top3 == D)
        switches += int(top0 != top3)
        act = bet_payout_hundredths(fav, top0, 0, A, B) + bet_payout_hundredths(fav, top3, 3, A, B)
        swp = bet_payout_hundredths(fav, top3, 0, A, B) + bet_payout_hundredths(fav, top0, 3, A, B)
        backwards += int(act < swp)
        val += act
        rev += swp

        m0 = z0_raw[fi_orig] - z0_raw[ui_orig]
        m3 = z3_raw[ui_orig] - z3_raw[fi_orig]
        Ds.append(0.5 * (m0 + m3))
        ll0 = -log_softmax_at(z0, fi)
        ll3 = -log_softmax_at(z3, ui)
        lls.append(0.5 * (ll0 + ll3))
        outs.append(0.5 * ((ll0 - inside_loss(m0)) + (ll3 - inside_loss(m3))))
        cases_cal.append((z0, fi, 0.5 / len(pairs)))
        cases_cal.append((z3, ui, 0.5 / len(pairs)))

    alpha_opt, cal_ll = profile_temperature(cases_cal)
    D_mean = mean(Ds)
    cal_D = alpha_opt * D_mean
    scale = 2 * len(pairs) * 100

    bw = None
    if base_dists is not None:
        dom = lost = inc = 0
        ap, aq = [], []
        for (c0, c3), (p0, p3) in zip(base_dists, dists, strict=True):
            d1, d2 = blackwell_deficiency(p0, p3, c0, c3)
            ap.append(d1)
            aq.append(d2)
            if d1 > 1e-4 and d2 <= 1e-4:
                dom += 1
            elif d2 > 1e-4 and d1 <= 1e-4:
                lost += 1
            elif d1 > 1e-4 and d2 > 1e-4:
                inc += 1
        bw = {
            "dom": dom,
            "lost": lost,
            "incomp": inc,
            "pos": mean(ap),
            "neg": mean(aq),
            "net": mean(ap) - mean(aq),
        }

    ll_mean = mean(lls)
    return {
        "hits": hits,
        "n": 2 * len(pairs),
        "wins": wins,
        "both": both,
        "neither": neither,
        "dist": dist_c,
        "switches": switches,
        "backwards": backwards,
        "payout": val / scale,
        "rnd_payout": 0.5 * (val + rev) / scale,
        "adv": (val - rev) / scale,
        "D": D_mean,
        "rank": mean(ranks),
        "random_rank": (mean(ranks) + mean(swapped_ranks)) / 2,
        "ll": ll_mean,
        "ll_rnd": ll_mean + 0.5 * D_mean,
        "outside": mean(outs),
        "alpha": alpha_opt,
        "cal_ll": cal_ll,
        "cal_D": cal_D,
        "cal_rnd": cal_ll + 0.5 * cal_D,
        "bw": bw,
        "dists": dists,
    }
