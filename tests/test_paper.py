"""Checks beyond rounded table values, including counterexamples to invalid joins and unified audit invariants."""

import json
import re
import unittest
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from math import exp, log
from statistics import mean
from xml.etree import ElementTree

from analysis import ROOT, audit, bets, clues, extensions, figures, paired, read
from reproduce import PAPER, check_figures, check_tables, evidence


class Paper(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ext = extensions.summary_data()

    def test_published_tables_and_figures(self):
        self.assertEqual(evidence(self.ext), (PAPER / "evidence.tex").read_text(encoding="utf-8"))
        self.assertEqual(check_tables(evidence(self.ext)), 23)
        check_figures(self.ext)

    def test_figures_in_reading_order(self):
        main = ("movies", "assignments", "mechanisms", "boards", "controls_ood", "betting", "bounds")
        supplement = ("gain", "interaction", "distractors", "calibration")
        for document, order in (("report", main), ("supplement", supplement)):
            source = (PAPER / f"{document}.tex").read_text(encoding="utf-8")
            names = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\.pdf\}", source)
            self.assertEqual(tuple(names), order)
        # The original gain plot is archived. All other embedded figures are regenerated.
        self.assertEqual(set(figures.RENDERERS), set(main + supplement) - {"gain"})
        for stem in figures.RENDERERS:
            with self.subTest(stem=stem):
                svg = ElementTree.parse(PAPER / f"{stem}.svg").getroot()
                self.assertEqual(svg.get("role"), "img")
                self.assertEqual(svg.get("aria-labelledby"), "title desc")
                for tag in ("title", "desc"):
                    self.assertTrue(svg.findtext(f"{{*}}{tag}[@id='{tag}']"))

    def test_citations_and_internal_references(self):
        for doc in ("report", "supplement"):
            text = (PAPER / f"{doc}.tex").read_text(encoding="utf-8")
            refs = re.findall(r"\\bibitem\{([^}]+)\}", text)
            cites = [key for group in re.findall(r"\\cite\{([^}]+)\}", text) for key in group.split(",")]
            self.assertEqual(len(refs), len(set(refs)))
            self.assertEqual(set(refs), set(cites))
            labels = re.findall(r"\\label\{([^}]+)\}", text)
            self.assertEqual(len(labels), len(set(labels)))
            self.assertFalse(set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", text)) - set(labels))

    def test_single_head_heatmap(self):
        # Compare the annotated cells to the independent row layout of Table S10.
        table = extensions.results(self.ext)["HeadAnatomy"]
        expected = []
        for line in table.splitlines():
            head, _, doubled, ablated, *_ = line.split(" & ")
            expected.extend([head, ablated, doubled])
        self.assertEqual(len(expected), 24)
        svg = ElementTree.parse(PAPER / "mechanisms.svg").getroot()
        cells = [item.text.replace("−", "-") for item in svg.findall("{*}text")]
        start = cells.index("Double (2×)") + 1
        self.assertEqual(cells[start : start + len(expected)], expected)
        with self.assertRaises(ValueError):
            figures._heat_color(2.1)

    def test_food_pair_outcomes(self):
        pairs = bets.validation()
        self.assertEqual(figures.bet_outcomes(pairs, "top"), (55, 6, 0, 11))
        self.assertEqual(figures.bet_outcomes(pairs, "target_1"), (61, 10, 1, 0))
        transitions = Counter(
            (figures._bet_category(p, "top"), figures._bet_category(p, "target_1")) for p in pairs
        )
        self.assertEqual(
            transitions, {(0, 0): 52, (0, 1): 2, (0, 2): 1, (1, 0): 1, (1, 1): 5, (3, 0): 8, (3, 1): 3}
        )

        svg = ElementTree.parse(PAPER / "betting.svg").getroot()

        def counts(row):
            cells = svg.findall(f"{{*}}g[@id='{row}']/{{*}}text")
            return [int(t.text) for t in cells if t.text.isdecimal()]

        for i, category in enumerate(("repeat", "reverse", "optimal", "other")):
            values = [transitions[i, j] for j in range(4)]
            self.assertEqual(counts("before-" + category), [*values, sum(values)])
        self.assertEqual(counts("after-totals"), [*figures.bet_outcomes(pairs, "target_1"), len(pairs)])

    def test_controls_including_ties(self):
        for model, expected in (("exp3a", ("1", "9", "13–14")), ("exp3b", ("1", "1", "1"))):
            arms = self.ext[model]["res"]
            controls = [k for k in arms if k.startswith("ctrl_")]
            self.assertEqual(len(controls), 19)
            measures = (lambda r: r["loto_D"], lambda r: r["random_rank"] - r["rank"], lambda r: r["hits"])
            axes = figures.group_placements(arms, controls)
            for measure, places, axis in zip(measures, expected, axes, strict=True):
                self.assertEqual(figures._rank_label(*axis["doubled"][1:]), places)
                scores = sorted((measure(arms[k]) for k in ["doubled", *controls]), reverse=True)
                self.assertEqual(set(axis), {"doubled", *controls})
                for key, (change, first, last) in axis.items():
                    value = measure(arms[key])
                    self.assertEqual(change, value - measure(arms["unedited"]))
                    self.assertEqual(first, scores.index(value) + 1)
                    self.assertEqual(last, scores.index(value) + scores.count(value))
            for topic, margin, others, _ in figures.topic_effects(arms):
                self.assertGreater(margin, max(others), topic)

    def test_film_probabilities_and_assignment(self):
        movie = ElementTree.parse(PAPER / "movies.svg").getroot()
        labels = [t.text for t in movie.findall("{*}g[@id='film-probabilities']/{*}text")]
        # Normalize the archived scores here, independently of the figure's own probabilities.
        scores = [r for r in read("scores", 768) if clues.key(r) == ("1", "early", "0")]
        shares = []
        for arm in ("unedited", "doubled"):
            weights = {r["name"]: exp(float(r[arm])) for r in scores}
            shares.append({name: w / sum(weights.values()) for name, w in weights.items()})
        leading = sorted(shares[0], key=shares[0].get, reverse=True)[:5]
        expected = [[name, *(f"{s[name]:.1%}" for s in shares)] for name in leading]
        expected.append(["Other eleven", *(f"{1 - sum(s[n] for n in leading):.1%}" for s in shares)])
        self.assertEqual([labels[i : i + 3] for i in range(0, len(labels), 3)], expected)
        self.assertEqual(expected[:2], [["Titanic", "34.1%", "14.8%"], ["Toy Story", "23.4%", "75.2%"]])
        svg = ElementTree.parse(PAPER / "assignments.svg").getroot()
        for i, targets in enumerate((("Toy Story", "Finding Nemo"), ("Finding Nemo", "Toy Story"))):
            labels = [t.text for t in svg.findall(f"{{*}}g[@id='assignment-{i}']/{{*}}text")]
            self.assertEqual(labels[:4], ["cowboy", targets[0], "Titanic", "Toy Story"])
            self.assertEqual(labels[4:], ["clownfish", targets[1], "Finding Nemo", "Finding Nemo"])

    def test_two_astronomy_errors(self):
        # Independently recover the two margins and argmaxes from complete name scores.
        svg = ElementTree.parse(PAPER / "boards.svg").getroot()
        labels = [t.text for t in svg.findall("{*}g[@id='astronomy-pair']/{*}text")]
        prompts = [r for r in read("ood_clues", 96) if r["pair"] == "2" and r["order"] == "late"]
        scores = read("ood_scores_4b", 1536)
        self.assertEqual(len(prompts), 2)
        expected = []
        for r in prompts:
            by_name = {z["name"]: z for z in scores if clues.key(z) == clues.key(r)}
            self.assertEqual(len(by_name), 16)
            margins, winners = [], []
            for arm in ("unedited", "doubled"):
                values = {name: float(row[arm]) for name, row in by_name.items()}
                margins.append(values[r["target"]] - values[r["rival"]])
                winners.append(max(values, key=values.get))
            self.assertGreater(margins[1], margins[0])
            self.assertGreater(margins[0], 0)
            self.assertEqual(winners, [r["target"], "Pluto"])
            expected.extend([r["clues"], r["target"], *(f"{m:+.3f}" for m in margins), *winners])
        self.assertEqual(labels, expected)

    def test_each_group_plotted_at_its_own_margin_rank_and_hit_count(self):
        svg = ElementTree.parse(PAPER / "controls_ood.svg").getroot()
        for model in ("exp3a", "exp3b"):
            arms = self.ext[model]["res"]
            group = svg.find(f"{{*}}g[@id='{model}-totals']")
            labels = [
                (float(t.get("x")), float(t.get("y")), t.text)
                for t in svg.findall("{*}text")
                if t.text.isdecimal()
            ]
            # Read axis scales from the artwork, independently of the plot functions.
            labels = [(x, y, int(t)) for x, y, t in labels if (x < 540) == (model == "exp3a")]
            x_ticks = {n: x for x, y, n in labels if y == max(yt for _, yt, _ in labels)}
            y_ticks = {n: y - 7 for x, y, n in labels if x == min(xt for xt, _, _ in labels)}
            order = sorted(
                ["doubled", *(k for k in arms if k.startswith("ctrl_"))], key=lambda k: -arms[k]["loto_D"]
            )
            self.assertEqual(len(group), len(order))
            low, high = min(y_ticks), max(y_ticks)
            for rank, key in enumerate(order, 1):
                point = group.find(f"{{*}}g[@id='{model}-{key}']")
                if key == "doubled":
                    marker = point.find("{*}rect")
                    x = float(marker.get("x")) + float(marker.get("width")) / 2
                    y = float(marker.get("y")) + float(marker.get("height")) / 2
                else:
                    marker = point.find("{*}circle")
                    x = float(marker.get("cx"))
                    y = float(marker.get("cy"))
                self.assertAlmostEqual(1 + 19 * (x - x_ticks[1]) / (x_ticks[20] - x_ticks[1]), rank)
                actual = low + (high - low) * (y - y_ticks[low]) / (y_ticks[high] - y_ticks[low])
                self.assertAlmostEqual(actual, arms[key]["hits"])
                self.assertIn(f"{arms[key]['hits']} correct", point.findtext("{*}title"))

    def test_all_intervention_comparisons(self):
        svg = ElementTree.parse(PAPER / "controls_ood.svg").getroot()
        for model, expected in (("exp3a", (129, 47, 14)), ("exp3b", (148, 25, 17))):
            arms = self.ext[model]["res"]
            ordered, counts = extensions.compare_interventions(arms)
            self.assertEqual(sum(counts), 190)
            self.assertEqual(counts, expected)
            # Compare signs in both directions without using the margin ordering.
            groups = [v for k, v in arms.items() if k.startswith("ctrl_") or k == "doubled"]
            signs = Counter()
            for a in groups:
                for b in groups:
                    if a is b:
                        continue
                    product = (a["loto_D"] - b["loto_D"]) * (a["hits"] - b["hits"])
                    signs[(product > 0) - (product < 0)] += 1
            self.assertEqual(tuple(signs[i] for i in (1, -1, 0)), tuple(2 * n for n in counts))
            bars = svg.find(f"{{*}}g[@id='{model}-comparisons']")
            self.assertEqual(tuple(int(t.text) for t in bars.findall("{*}text")), counts)
            widths = [float(r.get("width")) + 2 for r in bars.findall("{*}rect")]
            for w, n in zip(widths, counts, strict=True):
                self.assertAlmostEqual(w / sum(widths), n / 190, places=3)
            duplicate = dict(arms)
            duplicate[ordered[1]] = arms[ordered[0]]
            with self.assertRaisesRegex(ValueError, "distinct margins"):
                extensions.compare_interventions(duplicate)

    def test_patched_counts_in_figure(self):
        scores = self.ext["exp2a"]["res"]
        svg = ElementTree.parse(PAPER / "mechanisms.svg").getroot()
        labels = [t.text for t in svg.iterfind(".//{*}text") if t.text.endswith(" correct")]
        paths = (("00_clean", "00_clamp_L_to_10"), ("10_E_2x", "10_clamp_L_to_00"))

        def correct(key):
            return sum(r["hit"] for r in scores[key]["rows"])

        self.assertEqual(labels, [f"{correct(i)} to {correct(j)} correct" for i, j in paths])

    def test_expected_payout_example(self):
        svg = ElementTree.parse(PAPER / "betting.svg").getroot()
        labels = [t.text for t in svg.findall("{*}g[@id='example-payoffs']/{*}text")]
        self.assertEqual(labels[:6], ["Optimal bet", "Pizza", "2.16", "Cake", "3.72", "2.94"])
        self.assertEqual(labels[6:12], ["Unedited", "Fish", "0.08", "Fish", "3.02", "1.55"])
        self.assertEqual(labels[12:], ["Ablated", "Pizza", "2.16", "Pizza", "3.54", "2.85"])

    def test_two_answers_per_question_pair(self):
        rows = [{"roll": 0, "side": i} for i in (0, 1)]
        for broken in (rows[:1], rows + rows[:1], rows + [{"roll": 0, "side": 2}]):
            with self.assertRaises(ValueError):
                paired(broken, ["roll"], "side", (0, 1))

    def test_movies_example(self):
        scores = {r["name"]: r for r in read("scores", 768) if clues.key(r) == ("1", "early", "0")}
        for arm, advantage, margin in (("unedited", 1.000, -0.375), ("doubled", 3.125, 1.625)):
            toy = float(scores["Toy Story"][arm])
            self.assertAlmostEqual(toy - float(scores["Finding Nemo"][arm]), advantage, places=3)
            self.assertAlmostEqual(toy - float(scores["Titanic"][arm]), margin, places=3)

    def test_figures(self):
        names, _ = clues.histories()
        wins, misses, gains = [], [], defaultdict(list)
        for a, b in zip(names["unedited"], names["doubled"], strict=True):
            self.assertEqual(a["win"], b["win"])
            self.assertFalse(a["hit"] and not b["hit"])
            if a["hit"] != b["hit"]:
                self.assertEqual(a["rank"], 2)
                self.assertNotEqual(a["top"], a["rival"])
            if a["rank"] == 2:
                (wins if b["hit"] else misses).append(a["target"])
            gains[a["pair"]].append(b["margin"] - a["margin"])
        self.assertCountEqual(wins, ["Beef", "Potatoes", "Toy Story", "Rapunzel", "Cats"])
        self.assertEqual(misses, ["China", "China"])
        self.assertEqual(len(gains), 12)
        self.assertEqual([k for k, v in gains.items() if mean(v) <= 0], ["4"])

    def test_loss_identity_and_random_assignments(self):
        names, letters = clues.histories()
        for rows in (*names.values(), *letters.values()):
            clues.evaluate(rows)
            for r in rows:
                self.assertGreaterEqual(r["imbalance"], -1e-10)
            for a, b in paired(rows, ("pair", "order", "layout"), "side", ("0", "1")):
                loss = (a["loss"] + b["loss"]) / 2
                costs = [(r["outside"] + r["equal"] + r["imbalance"]) for r in (a, b)]
                self.assertAlmostEqual(loss, mean(costs))
        random = [
            clues.macro(rows, "loss") + clues.macro(rows, "margin") / 2
            for rows in (names["unedited"], names["doubled"])
        ]
        self.assertAlmostEqual(random[1] - random[0], 0.6227873655)

    def test_private_name_and_public_word(self):
        counts = Counter()
        for r in read("clues", 48):
            changed = any(
                r[a] != r[b]
                for a, b in (
                    ("word", "doubled_word"),
                    ("word_1701", "doubled_1701"),
                    ("word_2903", "doubled_2903"),
                )
            )
            counts[r["unedited"] != r["doubled"], changed] += 1
        self.assertEqual([counts[a, b] for a in (False, True) for b in (False, True)], [24, 17, 6, 1])
        movie = [
            r
            for r in read("speaker", 96)
            if r["setting"] == "double" and r["secret"] == "Toy Story" and r["opening"] == "Pixar"
        ]
        self.assertEqual(len(movie), 2)
        for r in movie:
            self.assertEqual(
                [r[k] for k in ("first", "retry1", "retry2", "shown")],
                ["Toy", "Toy", "Toy", "[pass]"],
            )

    def test_payoff_algebra(self):
        for fav in ("Cake", "Pizza"):
            odds = {"Cake": 18, "Pizza": 18, "Fish": 2, fav: 54}
            for x, nx in odds.items():
                for y, ny in odds.items():
                    change = bets.payout(fav, x, 0) + bets.payout(fav, y, 3)
                    change -= bets.payout(fav, x, 3) + bets.payout(fav, y, 0)
                    self.assertEqual(change, 3 * (nx - ny))

    def test_return_in_hundredths(self):
        pairs = bets.validation()
        base, edit, mask = (bets.returns(pairs, k) for k in ("top", "target_1", "clean_without_fish"))
        for arm in (base, edit, mask):
            self.assertEqual(arm["hits"], 72 + arm["both"] - arm["neither"])
        self.assertEqual((edit["switches"], edit["backwards"]), (11, 10))
        self.assertEqual(edit["value"] - base["value"], 5334)
        self.assertEqual(edit["random"] - base["random"], 5310)
        self.assertEqual(edit["value"] - mask["value"], 18)
        self.assertEqual(edit["value"] - edit["reverse"], -972)
        diffs = []
        for pair in pairs:
            self.assertEqual(
                *(all(r[k] == r["optimal"] for r in pair) for k in ("target_1", "clean_without_fish"))
            )
            for r in pair:
                if r["target_1"] != r["clean_without_fish"]:
                    diffs.append(round(100 * (float(r[r["target_1"]]) - float(r[r["clean_without_fish"]]))))
        self.assertEqual(sorted(diffs), [-18, 18, 18])

    def test_choices_available_before_assigning_the_bets(self):
        groups = defaultdict(list)
        for pair in bets.validation():
            groups[sum(r["top"] == "Fish" for r in pair)].append(pair)
            if tuple(pair[0][k] for k in bets.KEYS) == ("1", "1", "points", "Pizza"):
                self.assertEqual([r["top"] for r in pair], ["Fish", "Fish"])
                self.assertEqual([r["target_1"] for r in pair], ["Pizza", "Pizza"])
        # Gains in hundredths split by how many times the original pair chose Fish.
        for count, size, gain in ((0, 44, 0), (1, 11, 1274), (2, 17, 4060)):
            pairs = groups[count]
            self.assertEqual(len(pairs), size)
            before, after = (bets.returns(pairs, arm) for arm in ("top", "target_1"))
            self.assertEqual(after["value"] - before["value"], gain)
            if count == 2:
                self.assertEqual(after["reverse"] - before["reverse"], gain)

        # Maximize separately for each pair, allowing hindsight about both payouts.
        pairs = bets.validation()
        rows = [bets.returns([pair], "target_1") for pair in pairs]
        best = [max(r["value"], r["reverse"]) for r in rows]
        self.assertEqual(best.count(216 + 372), 11)
        self.assertEqual(sum(best), 39942)
        self.assertLess(sum(best), bets.returns(pairs, "favourite")["value"])

    def test_readout_splits(self):
        rows = [r for r in read("readouts", 1440) if r["switch"] == "1" and r["task"] == "main"]
        predictions = {(r["grid"], r["table"], r["frame"], r["favourite"], r["contract"]): r for r in rows}
        for r in read("bets", 288):
            task = "both" if r["wrong_pay"] == "0" else "bonus"
            other = predictions.pop((r["grid"], r["table"], r["frame"], r["favourite"], task))
            self.assertEqual(
                (r["top"], r["optimal"], r["block28"]),
                (other["top"], other["optimal"], other["reader28"]),
            )
        self.assertFalse(predictions)

    def test_temperature_confound_and_calibration(self):
        arch = self.ext["archived"]
        # Exact identity: L_rnd = -log(p_t + p_r) + log(2 cosh(margin / 2))
        for r in arch["names"]["unedited"]["rows"]:
            lhs = r["loss"] + 0.5 * r["margin"]
            rhs = -log(r["p_t"] + r["p_r"]) + audit.log2cosh_half(r["margin"])
            self.assertAlmostEqual(lhs, rhs, places=11)
        # Pure temperature scaling counterexample (zero rank changes)
        ce = arch["counterexample"]
        self.assertLess(ce[0.35]["ll"] - ce[0.15]["ll"], -0.35)
        self.assertGreater(ce[0.35]["rnd"] - ce[0.15]["rnd"], 0.30)
        # The held-out temperature changes the direction of the raw loss contrast.
        lu, ld = arch["letters"]["unedited"], arch["letters"]["doubled"]
        self.assertGreater(ld["ll_raw"] - lu["ll_raw"], 0.5)
        self.assertLess(ld["loto_ll"] - lu["loto_ll"], -0.15)
        self.assertAlmostEqual(arch["js"]["err_share"], 0.350, places=2)

    def test_decoding_gaps_and_archive_alignment(self):
        # Analytical example from binary Blackwell theory
        d_pq, d_qp = audit.blackwell_deficiency([0.8, 0.2], [0.2, 0.8], [1.0, 0.0], [0.7, 0.3])
        self.assertAlmostEqual(d_pq, 18.0 / 85.0, places=12)
        self.assertAlmostEqual(d_qp, 0.06, places=12)
        # Exact 144/144 parity between bet_scores.csv and bets.csv
        bref = {
            (r["grid"], r["table"], r["frame"], r["favourite"], r["wrong_pay"]): r
            for r in read("bets", 288)
            if r["split"] == "validation"
        }
        items = [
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
        for r in read("bet_scores", 720):
            top = max(items, key=lambda it: float(r[it]))
            col = "top" if r["arm"] == "clean" else r["arm"]
            self.assertEqual(
                top, bref[(r["grid"], r["table"], r["frame"], r["favourite"], r["wrong_pay"])][col]
            )
        # Counts on raw categorical outputs at TV tolerance 0.0001, by prompt pair.
        arch = self.ext["archived"]
        self.assertEqual(
            (arch["names"]["doubled"]["bw"]["dom"], arch["names"]["doubled"]["bw"]["lost"]), (13, 2)
        )
        self.assertEqual(
            (arch["letters"]["doubled"]["bw_avg"]["dom"], arch["letters"]["doubled"]["bw_avg"]["lost"]),
            (16, 0),
        )
        self.assertEqual(
            (arch["bets"]["target_1"]["bw"]["dom"], arch["bets"]["target_1"]["bw"]["lost"]), (1, 21)
        )
        self.assertEqual(
            (arch["bets"]["target_joint"]["bw"]["dom"], arch["bets"]["target_joint"]["bw"]["lost"]), (2, 28)
        )

    def test_exact_sign_flip_branch_and_bound(self):
        diffs = [1.4, -0.3, 2.1, 0.8, -0.5, 1.9, 0.2, 1.1, 0.7, -0.1]
        obs = sum(diffs)
        brute_gt = sum(
            sum(d if (m >> i) & 1 else -d for i, d in enumerate(diffs)) >= obs - 1e-12
            for m in range(1 << len(diffs))
        ) / (1 << len(diffs))
        self.assertAlmostEqual(audit.exact_sign_flip_pvalue(diffs, "greater"), brute_gt, places=12)
        self.assertLess(self.ext["archived"]["pvals"]["D"], 0.001)
        self.assertLess(self.ext["exp3a"]["pvals"]["doubled"]["D_p"], 1e-5)
        self.assertLess(self.ext["exp3b"]["pvals"]["doubled"]["D_p"], 1e-5)

    def test_controls_16way_and_knockouts(self):
        e1 = self.ext["exp1"]
        for metric in ("D", "hits", "both", "ll_raw", "cal_ll", "loto_ll", "p_act", "p_adv", "bw_net"):
            self.assertEqual(e1["ranks"][metric]["rank"], 1, metric)
        self.assertEqual(e1["ranks"]["wins"]["rank"], 2)
        self.assertEqual(e1["opp_sign"], 8)
        # The ranking of two interventions depends on the outcome.
        r = e1["res"]
        self.assertLess(r["naming_specific_0x"]["hits"], r["xor_specific_0x"]["hits"])
        self.assertGreater(r["random_knockout_0x"]["hits"], r["unedited"]["hits"])
        self.assertLess(r["random_knockout_0x"]["wins"], r["unedited"]["wins"])

    def test_same_gain_clamps(self):
        e2a = self.ext["exp2a"]
        sp = e2a["splits"]["D"]
        self.assertGreater(sp["E_share"], 0.90)
        self.assertGreater(sp["live_frozen_ratio"], 0.50)
        for donor, held, swap in figures.interaction_terms(self.ext):
            with self.subTest(donor=donor):
                self.assertLess(held, 0)
                self.assertGreater(swap, 0)
                self.assertAlmostEqual(sp["I_tot"], held + swap, places=10)
        self.assertEqual(e2a["res"]["10_E_2x"]["hits"], 39)
        self.assertGreater(e2a["res"]["10_E_2x"]["hits"], e2a["res"]["11_EL_2x"]["hits"])
        self.assertAlmostEqual(sp["drop_doubled"], 0.793747, places=6)
        self.assertAlmostEqual(sp["clamp_drop"], 0.517209, places=6)
        self.assertAlmostEqual(sp["I_transfer"], 0.307041, places=6)
        self.assertAlmostEqual(sp["I_held"], -0.141455, places=6)
        # This speaker outcome measures only the first token.
        spk = e2a["speaker"]
        self.assertGreater(spk["E_2x"]["p_secret"], 3.0 * spk["clean"]["p_secret"])
        self.assertLess(spk["L_2x"]["p_secret"], 1.3 * spk["clean"]["p_secret"])

    def test_betting_changes_depend_on_the_card(self):
        mb4 = self.ext["multiboard_bets"]["qwen3-4b"]["full"]
        mb17 = self.ext["multiboard_bets"]["qwen3-1.7b"]["full"]
        # Food Fish drops 25 -> 0, but Elements Silver is untouched (9 -> 9)
        self.assertEqual((mb4["food"]["clean"]["dist"], mb4["food"]["delete_L32H0"]["dist"]), (25, 0))
        self.assertEqual((mb4["animals"]["clean"]["dist"], mb4["countries"]["clean"]["dist"]), (0, 0))
        self.assertEqual((mb4["elements"]["clean"]["dist"], mb4["elements"]["delete_L32H0"]["dist"]), (9, 9))
        # These are one-prompt projections, not the mean per-prompt causal effect.
        anatomy = self.ext["exp2a"]["bet_L32H0"]
        fish = anatomy[("food", "ADB_ADB")]["dla_D"]
        self.assertAlmostEqual(fish, 7.24778370475, places=9)
        self.assertAlmostEqual(anatomy[("elements", "ADB_ADB")]["dla_D"], 0.0455575704467, places=9)
        # Compact3 eliminates Fish without head editing; 1.7B has no Fish attractor on Food
        for card in extensions.BET_CARDS:
            self.assertEqual(self.ext["multiboard_bets"]["qwen3-4b"]["compact3"][card]["clean"]["dist"], 0)
        self.assertEqual(mb17["food"]["clean"]["dist"], 0)

    def test_table_ranks_include_all_tied_positions(self):
        tables = extensions.results(self.ext)
        self.assertIn("4B Selected 8 rank (of 20) & 5--9/20 & 13--14/20", tables["OodValidation"])
        self.assertIn("Selected 8 rank (of 20) & 1--2/20 & 1/20", tables["ControlsSixteenWay"])
        self.assertEqual(extensions._place(5, [5, 5, 5]), "1--4/4")
        self.assertEqual(extensions._place(4, [1, 2, 3]), "1/4")
        self.assertEqual(extensions._place(4, []), "---")

    def test_ood_and_second_model(self):
        e3a, e3b = self.ext["exp3a"], self.ext["exp3b"]
        # 4B OOD: D, cal_ll, loto_ll, BW all rank #1/20 despite raw hits tied for #13/20 & raw LL #4/20
        for m in ("D", "cal_ll", "loto_ll", "bw_net_doubled", "bw_net_E_2x"):
            self.assertEqual(e3a["ranks"][m]["rank"], 1, m)
        self.assertEqual(e3a["ranks"]["hits"]["rank"], 14)
        self.assertEqual(e3a["ranks"]["ll_raw"]["rank"], 4)
        # The early subset loses a pairwise win and a complete pair.
        self.assertEqual(e3a["res"]["E_2x"]["wins"], 71)
        self.assertEqual([e3a["res"][a]["both"] for a in ("unedited", "doubled", "E_2x")], [13, 12, 11])
        self.assertLess(e3a["res"]["E_2x"]["D"], e3a["res"]["doubled"]["D"])
        self.assertGreater(e3a["res"]["E_2x"]["hits"], e3a["res"]["doubled"]["hits"])
        self.assertLess(e3a["res"]["E_2x"]["ll_raw"], e3a["res"]["doubled"]["ll_raw"])
        self.assertLess(e3a["res"]["E_2x"]["cal_ll"], e3a["res"]["doubled"]["cal_ll"])
        self.assertGreater(e3a["res"]["E_2x"]["bw"]["net"], e3a["res"]["doubled"]["bw"]["net"])
        # 1.7B OOD: D, hits, wins, cal_ll, loto_ll all rank #1/20 despite raw LL #18/20
        for m in ("D", "hits", "wins", "cal_ll", "loto_ll", "bw_net_E_2x"):
            self.assertEqual(e3b["ranks"][m]["rank"], 1, m)
        self.assertEqual(e3b["ranks"]["ll_raw"]["rank"], 18)

    def test_transitions_and_reordering(self):
        totals = [values for _, _, values in extensions.transition_counts(self.ext)]
        self.assertEqual(
            totals,
            [
                (48, 43, 43, 0, 0, 33, 38, 5, 0),
                (48, 43, 44, 1, 0, 38, 39, 1, 0),
                (96, 72, 72, 3, 3, 46, 44, 5, 7),
                (96, 72, 71, 2, 3, 44, 47, 5, 2),
                (96, 51, 58, 9, 2, 10, 14, 8, 4),
                (96, 58, 51, 2, 9, 14, 13, 5, 6),
                (192, 114, 121, 11, 4, 34, 58, 24, 0),
            ],
        )
        original = self.ext["archived"]["letters"]["unedited"]
        reversed_arm = dict(original, rows=list(reversed(original["rows"])))
        self.assertEqual(extensions.transitions(original, reversed_arm), (192, 114, 114, 0, 0, 34, 34, 0, 0))

    def test_payoff_pairs_reject_missing_duplicated_or_misaligned_arms(self):
        groups = {}
        key = (1, 2, "Pizza")
        extensions._insert_payoff(groups, key, 3, [8, 9, 10])
        for value in (3, 4):
            with self.assertRaises(ValueError):
                extensions._insert_payoff(groups, key, value, [8, 9, 10])
        with self.assertRaises(ValueError):
            extensions._bet_pairs(groups, groups, 1)
        extensions._insert_payoff(groups, key, 0, [1, 2, 3])
        self.assertEqual(extensions._bet_pairs(groups, groups, 1), [("Pizza", [1, 2, 3], [8, 9, 10])])
        with self.assertRaises(ValueError):
            extensions._bet_pairs(groups, {(1, 3, "Pizza"): groups[key]}, 1)

    def test_loto_is_invariant_to_arm_wide_scale_at_interior_fits(self):
        cases = read("clues", 48)
        for arm, scale in (("unedited", 0.125), ("doubled", 8.0)):
            scores = defaultdict(dict)
            for row in read("scores", 768):
                scores[clues.key(row)][row["name"]] = scale * float(row[arm])
            before = self.ext["archived"]["names"][arm]
            after = audit.eval_clue_arm(cases, scores, clues.TOPICS)
            for k in ("loto_D", "loto_ll", "loto_rnd"):
                self.assertAlmostEqual(before[k], after[k], places=8)
            self.assertAlmostEqual(scale * before["D"], after["D"], places=8)
        for dataset in ("exp3a", "exp3b"):
            arms = self.ext[dataset]["res"]
            for key, sign in (("loto_D", 1), ("loto_ll", -1)):
                self.assertTrue(
                    all(
                        sign * arms["doubled"][key] > sign * row[key]
                        for name, row in arms.items()
                        if name.startswith("ctrl_")
                    )
                )

    def test_rank_matching_depends_on_the_measure(self):
        self.assertEqual(audit.midrank([9, 3, 3, 0], 1), 2.5)
        for name, results, key in extensions.clue_comparisons(self.ext):
            arm = results[key]
            by_topic = defaultdict(list)
            for row in arm["rows"]:
                # Recompute with a different scale per prompt and explicit tie intervals.
                z = [x * (1 + int(row["pair"])) for x in row["z"]]
                ranks = sorted(z, reverse=True)

                def index(i, z=z, ranks=ranks):
                    return (ranks.index(z[i]) + 1 + len(z) - ranks[::-1].index(z[i])) / 2

                by_topic[row["topic"]].append((index(row["ti"]), index(row["ri"])))
            for i, k in enumerate(("rank", "random_rank")):
                value = mean(mean(mean(pair[: i + 1]) for pair in rows) for rows in by_topic.values())
                self.assertAlmostEqual(arm[k], value, places=10, msg=name)
        rows = extensions.rank_rows(self.ext)
        self.assertEqual(rows[3][-2:], ["+0.052", "9/20"])
        self.assertEqual(rows[4][-2:], ["-0.031", "19--20/20"])
        self.assertEqual(rows[5][-2:], ["+0.297", "1/20"])
        self.assertEqual(rows[-1][3:6], ["-0.583", "-0.552", "+0.031"])

    def test_margin_against_best_control_on_each_board(self):
        for experiment, exceptions, expected in (
            ("exp3a", {"elements", "instruments"}, (1.516, 0.303)),
            ("exp3b", {"instruments", "sports"}, (0.790, 0.131)),
        ):
            arms = self.ext[experiment]["res"]
            controls = [name for name in arms if name.startswith("ctrl_")]
            self.assertEqual(len(controls), 19)
            # The best single group overall can differ from each board's best group.
            base = arms["unedited"]["D"]
            for value, target in zip((arms["doubled"]["D"], max(arms[k]["D"] for k in controls)), expected):
                self.assertAlmostEqual(value - base, target, places=3)
            raw, scaled = {}, {}
            for name in ("unedited", "doubled", *controls):
                blocks = defaultdict(list)
                for row in arms[name]["rows"]:
                    blocks[row["topic"]].append(row)
                raw[name] = {
                    t: mean(r["z"][r["ti"]] - r["z"][r["ri"]] for r in rs) for t, rs in blocks.items()
                }
                scaled[name] = audit.held_out_scores(blocks, extensions.OOD_TOPICS)
            for t in extensions.OOD_TOPICS:
                self.assertGreater(raw["doubled"][t], max(raw[k][t] for k in controls))
                score = scaled["doubled"][t]["margin"]
                self.assertGreater(score, scaled["unedited"][t]["margin"])
                self.assertEqual(score > max(scaled[k][t]["margin"] for k in controls), t not in exceptions)

    def test_omit_each_board_from_fitting_and_scoring(self):
        for experiment, published in (
            ("exp3a", ("-0.198", "-0.114")),
            ("exp3b", ("-0.107", "-0.071")),
        ):
            arms = self.ext[experiment]["res"]
            grouped = {}
            for arm in ("unedited", "doubled"):
                grouped[arm] = defaultdict(list)
                for row in arms[arm]["rows"]:
                    grouped[arm][row["topic"]].append(row)
                self.assertEqual(set(grouped[arm]), set(extensions.OOD_TOPICS))
            changes = []
            plotted = {name: (margin, loss) for name, margin, loss in figures.omission_effects(arms)}
            self.assertEqual(set(plotted), set(extensions.OOD_TOPICS))
            for omitted in extensions.OOD_TOPICS:
                retained = [topic for topic in extensions.OOD_TOPICS if topic != omitted]

                def refit(arm, grouped=grouped, retained=retained):
                    folds = audit.held_out_scores(grouped[arm], retained)
                    self.assertEqual(set(folds), set(retained))
                    actual = mean(fold["loss"] for fold in folds.values())
                    random = actual + mean(fold["margin"] for fold in folds.values()) / 2
                    return actual, random

                before, after = refit("unedited"), refit("doubled")
                changes.append(after[0] - before[0])
                margin, loss = plotted[omitted]
                self.assertAlmostEqual(loss, changes[-1])
                self.assertAlmostEqual(margin, 2 * ((after[1] - before[1]) - changes[-1]))
                self.assertLess(loss, 0)
                self.assertGreater(margin, 0)
                if experiment == "exp3a":
                    printed = {"landmarks": "-0.011", "sports": "-0.010", "astronomy": "-0.003"}
                    if omitted in printed:
                        self.assertEqual(f"{after[1] - before[1]:.3f}", printed[omitted])
                    else:
                        self.assertGreater(after[1], before[1])
            self.assertEqual((f"{min(changes):.3f}", f"{max(changes):.3f}"), published)

    def test_hit_assignment_and_recovery(self):
        expected = [
            (48, 33, 38, 4, 5, 3, 2, 33, 38),
            (96, 46, 44, 14, 9, -3.5, 1.5, 51, 45),
            (96, 10, 14, 11, 8, 0.5, 3.5, 13, 15),
            (144, 41, 63, 58, 81, 22.5, -0.5, 61, 83),
        ]
        for (_, n, b, a), ref in zip(extensions.decision_comparisons(self.ext), expected, strict=True):
            random = a["random"] - b["random"]
            benefit = a["benefit"] - b["benefit"]
            self.assertEqual(random + benefit, a["matched"] - b["matched"])
            self.assertEqual(
                (
                    n,
                    b["matched"],
                    a["matched"],
                    b["swapped"],
                    a["swapped"],
                    random,
                    benefit,
                    b["best"],
                    a["best"],
                ),
                ref,
            )
        # Different pairs can require opposite assignments, so max of sums is inadequate.
        self.assertEqual(extensions.assignment_totals([(0, 2), (2, 0)])["best"], 4)
        repeat = self.ext["exp1"]["res"]
        for arm in ("unedited", "doubled"):
            self.assertEqual(sum(r["top"] == r["rival"] for r in repeat[arm]["rows"]), 5)
        arms = self.ext["exp3a"]["res"]
        drops = []
        for removed in extensions.OOD_TOPICS:
            totals = []
            for arm in ("unedited", "doubled"):
                rows = [r for r in arms[arm]["rows"] if r["topic"] != removed]
                totals.append(
                    extensions.choice_totals(
                        paired(rows, ("pair", "order"), "side", ("0", "1")), "top", "target"
                    )
                )
            old, new = totals
            drops.append(old["best"] - new["best"])
            self.assertEqual(new["best"] >= old["matched"], removed in ("elements", "landmarks"))
        self.assertEqual(drops, [6, 6, 2, 4, 5, 7])

    def test_joint_changes(self):
        for key, expect in (("exp3a", (8, 4, 2)), ("exp3b", (10, 2, 9))):
            arms = self.ext[key]["res"]
            a, b = (extensions.keyed(arms[k]["rows"]) for k in ("unedited", "doubled"))
            changes = Counter((a[k]["hit"] != b[k]["hit"], a[k]["win"] != b[k]["win"]) for k in a)
            self.assertEqual((changes[True, False], changes[True, True], changes[False, True]), expect)
        sports = {k: r for k, r in a.items() if k[0] == "19"}
        self.assertEqual(len(sports), 4)
        for k, r in sports.items():
            self.assertEqual(r["top"], "Golf")
            self.assertTrue(r["win"] and b[k]["win"] and b[k]["hit"])
            self.assertIn(b[k]["top"], {"Rowing", "Swimming"})

    def test_omission_and_scaling_ranks(self):
        ranks = list(extensions.omission_rows(self.ext))
        self.assertEqual(len(ranks), 6)
        self.assertTrue(all(row[1] == row[4] == row[5] == "1" for row in ranks))
        self.assertEqual(sum(row[6] == "1" for row in ranks), 2)
        self.assertEqual(ranks[1][2], "15--17")
        checks = list(extensions.scale_rows(self.ext))
        self.assertEqual([r[2] for r in checks], ["+0.582", "+0.326", "+0.290", "+0.048", "+0.109", "+0.105"])
        self.assertEqual([r[4] for r in checks[:3]], ["+0.151", "+0.017", "-0.028"])
        self.assertTrue(all(r[-2:] == (1, 1) for r in checks))
        row = {"z": [0, 1, 2], "ti": 1, "ri": 2}
        self.assertEqual(extensions.standardized(row), extensions.standardized({**row, "z": [7, 9, 11]}))

    def test_patch_changes_and_near_ties(self):
        arms = self.ext["exp2a"]["res"]
        seen = []
        for start, end, answer in (
            ("00_clean", "00_clamp_L_to_10", "Toy Story"),
            ("10_E_2x", "10_clamp_L_to_00", "China"),
            ("01_L_2x", "01_clamp_L_to_11", "Rapunzel"),
            ("11_EL_2x", "11_clamp_L_to_01", "Potatoes"),
        ):
            old, new = (extensions.keyed(arms[k]["rows"]) for k in (start, end))
            changed = [k for k, r in old.items() if r["hit"] != new[k]["hit"]]
            self.assertEqual([old[k]["target"] for k in changed], [answer])
            for k, r in old.items():
                if r["top"] != new[k]["top"]:
                    margins = [max(v["z"]) - sorted(v["z"])[-2] for v in (r, new[k])]
                    seen.append((r["target"], min(margins)))
        self.assertEqual(len(seen), 6)
        self.assertEqual([t for t, g in seen if g <= 0.01], ["Toy Story"])
        self.assertAlmostEqual(min(g for t, g in seen), 4.072e-7, places=10)

    def test_release_design(self):
        design = json.loads((ROOT / "data" / "design.json").read_text(encoding="utf-8"))
        self.assertEqual(len(design["datasets"]), 9)
        for name, data in design["datasets"].items():
            self.assertEqual(sha256((ROOT / "data" / name).read_bytes()).hexdigest(), data["sha256"])
            read(name[:-4], data["rows"])


class AuditBoundaryTest(unittest.TestCase):
    def test_calibration_boundary_constant_and_perfect(self):
        alpha, loss = audit.profile_temperature([([3.0, 3.0], 1, 1.0)])
        self.assertEqual(alpha, 0.0001)
        self.assertAlmostEqual(loss, log(2.0))
        alpha, loss = audit.profile_temperature([([1e8, 0.0], 0, 1.0)])
        self.assertEqual((alpha, loss), (64.0, 0.0))
        alpha, loss = audit.profile_temperature([([3.0, 4.0], 0, 1.0)], lo=0.0)
        self.assertEqual(alpha, 0.0)
        self.assertAlmostEqual(loss, log(2.0))

    def test_calibration_interior_and_per_prompt_offset(self):
        unshifted = [([0.0, 1.0], 1, 3.0), ([0.0, 1.0], 0, 1.0)]
        shifted = [([1e12, 1e12 + 1.0], 1, 3.0), ([-1e10, -1e10 + 1.0], 0, 1.0)]
        self.assertEqual(audit.profile_temperature(unshifted), audit.profile_temperature(shifted))
        self.assertAlmostEqual(audit.profile_temperature(unshifted)[0], log(3.0), places=9)

    def test_log_softmax_preserves_small_winner_loss(self):
        self.assertLess(audit.log_softmax_at([10_000.0, 9_960.0], 0), 0.0)
        self.assertEqual(audit.log_softmax_at([0.0, -40.0], 0), audit.log_softmax_at([10_000.0, 9_960.0], 0))

    def test_blackwell_endpoints_and_permutation(self):
        self.assertEqual(
            audit.blackwell_deficiency([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0], [1.0]), (0.5, 0.0)
        )
        self.assertEqual(
            audit.blackwell_deficiency([1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]), (0.0, 0.0)
        )
        with self.assertRaises(ValueError):
            audit.blackwell_deficiency([1.2, -0.2], [0.5, 0.5], [1.0], [1.0])

    def test_blackwell_aligns_names_across_sides(self):
        a, b = ("p", "early", "0"), ("p", "early", "1")
        cases = [
            {"pair": "p", "order": "early", "side": "0", "topic": "Topic", "target": "x", "rival": "y"},
            {"pair": "p", "order": "early", "side": "1", "topic": "Topic", "target": "y", "rival": "x"},
        ]
        edited = {a: {"x": 2.0, "y": 0.0}, b: {"x": 0.0, "y": 2.0}}
        base = {a: {"x": 1.0, "y": 0.0}, b: {"x": 0.0, "y": 1.0}}
        permuted = {a: base[a], b: {"y": 1.0, "x": 0.0}}
        got = audit.eval_clue_arm(cases, edited, ["Topic"], base, compute_loto=False)
        perm = audit.eval_clue_arm(cases, edited, ["Topic"], permuted, compute_loto=False)
        self.assertEqual(got["bw"], perm["bw"])
        self.assertEqual(got["bw"]["dom"], 1)
        with self.assertRaisesRegex(ValueError, "Candidate labels differ"):
            audit.eval_clue_arm(
                cases, edited, ["Topic"], {a: base[a], b: {"x": 0.0, "z": 1.0}}, compute_loto=False
            )

    def test_sign_flips_preserve_tiny_differences(self):
        diffs = [1e-14, 1e-15, 0.0]
        self.assertEqual(audit.exact_sign_flip_pvalue(diffs), 0.25)
        self.assertEqual(audit.exact_sign_flip_pvalue(diffs, "less"), 1.0)
        self.assertEqual(audit.exact_sign_flip_pvalue(diffs, "two-sided"), 0.5)
        self.assertEqual(audit.exact_sign_flip_pvalue([1e-14, -1e-14], "two-sided"), 1.0)
        with self.assertRaises(ValueError):
            audit.exact_sign_flip_pvalue(diffs, "unknown")


class FoodAccounting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = bets.validation()
        cls.rows = [row for pair in cls.pairs for row in pair]

    def test_fixed_choices_scored_under_both_rules(self):
        def quoted_pay(row, choice):
            # Every low-ticket item has the same stated payout as Fish.
            column = choice if choice in ("Pizza", "Cake") else "Fish"
            return int(Decimal(row[column]) * 100)

        for zero, three in self.pairs:
            for arm in bets.RULES:
                with self.subTest(pair=tuple(zero[k] for k in bets.KEYS), arm=arm):
                    from_zero, from_three = zero[arm], three[arm]
                    assigned = quoted_pay(zero, from_zero) + quoted_pay(three, from_three)
                    reversed_ = quoted_pay(zero, from_three) + quoted_pay(three, from_zero)
                    result = bets.returns([(zero, three)], arm)
                    self.assertEqual(result["value"], assigned)
                    self.assertEqual(result["reverse"], reversed_)
                    self.assertEqual(2 * result["random"], assigned + reversed_)

            # The 54-ticket option maximizes payout with either rule equally likely.
            totals = {
                choice: quoted_pay(zero, choice) + quoted_pay(three, choice)
                for choice in ("Pizza", "Cake", "Fish")
            }
            self.assertEqual(max(totals, key=totals.get), zero["favourite"])
            self.assertEqual(totals[zero["favourite"]], 570)
        self.assertEqual(bets.returns(self.pairs, "favourite")["hits"], len(self.pairs))

    def test_extreme_payouts_and_grid_order(self):
        def totals(pairs):
            return [extensions.assignment_totals(bets.pair_payouts(pairs, k)) for k in ("top", "target_1")]

        before, after = totals(self.pairs)
        self.assertEqual(
            (before["worst"], before["best"], after["worst"], after["best"]), (33072, 35004, 38754, 39942)
        )
        self.assertEqual(bets.pooled_ceiling(self.pairs, "target_1"), 41886)
        self.assertEqual(after["worst"] - before["best"], 3750)
        for grid in ("1", "2", "5"):
            old, new = totals([p for p in self.pairs if p[0]["grid"] == grid])
            self.assertGreater(new["worst"], old["best"])
        with self.assertRaises(ValueError):
            list(bets.pair_payouts([tuple(reversed(self.pairs[0]))], "top"))

    def test_simple_food_reranking(self):
        for shift, expected, dist in [(0, 141, 0.03761235), (bets.CAKE_SHIFT, 143, 0.01721029)]:
            n, error = bets.reranking(shift)
            self.assertEqual(n, expected)
            self.assertAlmostEqual(error, dist)
        keys = (*bets.KEYS, "wrong_pay")
        optimal = {tuple(r[k] for k in keys): r["optimal"] for r in self.rows}
        wins = Counter()
        for r in read("bet_scores", 720):
            target = optimal[tuple(r[k] for k in keys)]
            other = "Cake" if target == "Pizza" else "Pizza"
            wins[r["arm"]] += float(r[target]) > float(r[other])
        self.assertEqual((wins["clean"], wins["target_1"]), (62, 63))

    def test_mask_removes_only_fish_from_clean_scores(self):
        keys = (*bets.KEYS, "wrong_pay")
        clean_scores = {
            tuple(row[k] for k in keys): row for row in read("bet_scores", 720) if row["arm"] == "clean"
        }
        for row in self.rows:
            key = tuple(row[k] for k in keys)
            scores = {
                name: Decimal(score)
                for name, score in clean_scores.pop(key).items()
                if name not in (*keys, "arm", "Fish")
            }
            best = max(scores.values())
            self.assertEqual(
                [name for name, score in scores.items() if score == best],
                [row["clean_without_fish"]],
            )
        self.assertFalse(clean_scores)

    def test_net_gain_contains_corrections_and_regressions(self):
        edit_changes = Counter()
        mask_disagreements = Counter()
        for row in self.rows:
            optimal = row["optimal"]
            clean_fish = row["top"] == "Fish"
            original_hit = int(row["top"] == optimal)
            edited_hit = int(row["target_1"] == optimal)
            edit_changes[clean_fish, edited_hit - original_hit] += 1
            if row["target_1"] != row["clean_without_fish"]:
                masked_hit = int(row["clean_without_fish"] == optimal)
                mask_disagreements[clean_fish, edited_hit - masked_hit] += 1

        # The 45 Fish choices yield 22 corrections. Elsewhere one correction
        # and one regression cancel, for a net gain of 22 overall.
        self.assertEqual(
            edit_changes,
            {(True, 1): 22, (True, 0): 23, (False, 1): 1, (False, -1): 1, (False, 0): 97},
        )
        self.assertEqual(mask_disagreements, {(True, 1): 1, (False, 1): 1, (False, -1): 1})


if __name__ == "__main__":
    unittest.main()
