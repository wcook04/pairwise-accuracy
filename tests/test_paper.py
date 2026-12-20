"""Checks beyond rounded table values, including counterexamples to invalid joins."""

import unittest
from collections import Counter, defaultdict
from statistics import mean

from analysis import bets, clues, paired, read
from reproduce import PAPER, check_example, evidence


class Paper(unittest.TestCase):
    def test_published_tables(self):
        self.assertEqual(evidence(), (PAPER / "evidence.tex").read_text(encoding="utf-8"))
        check_example()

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
        self.assertEqual(
            [counts[a, b] for a in (False, True) for b in (False, True)], [24, 17, 6, 1]
        )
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
            for x in odds:
                for y in odds:
                    change = bets.payout(fav, x, 0) + bets.payout(fav, y, 3)
                    change -= bets.payout(fav, x, 3) + bets.payout(fav, y, 0)
                    self.assertEqual(change, 3 * (odds[x] - odds[y]))

    def test_return_in_hundredths(self):
        pairs = bets.validation()
        base, edit, mask = (
            bets.returns(pairs, k) for k in ("top", "target_1", "clean_without_fish")
        )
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
                *(
                    all(r[k] == r["optimal"] for r in pair)
                    for k in ("target_1", "clean_without_fish")
                )
            )
            for r in pair:
                if r["target_1"] != r["clean_without_fish"]:
                    diffs.append(
                        round(100 * (float(r[r["target_1"]]) - float(r[r["clean_without_fish"]])))
                    )
        self.assertEqual(sorted(diffs), [-18, 18, 18])

    def test_readout_splits(self):
        rows = [r for r in read("readouts", 1440) if r["switch"] == "1" and r["task"] == "main"]
        predictions = {
            (r["grid"], r["table"], r["frame"], r["favourite"], r["contract"]): r for r in rows
        }
        for r in read("bets", 288):
            task = "both" if r["wrong_pay"] == "0" else "bonus"
            other = predictions.pop((r["grid"], r["table"], r["frame"], r["favourite"], task))
            self.assertEqual(
                (r["top"], r["optimal"], r["block28"]),
                (other["top"], other["optimal"], other["reader28"]),
            )
        self.assertFalse(predictions)


if __name__ == "__main__":
    unittest.main()
