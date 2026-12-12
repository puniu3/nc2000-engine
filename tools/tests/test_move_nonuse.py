"""Synthetic counterexamples for the move non-use analysis."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import move_nonuse as audit
sys.path.pop(0)


class MoveEvidenceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.prior = audit.Prior.__new__(audit.Prior)
        self.prior.signatures = {s: s for s in ("suicune", "zapdos", "snorlax", "starmie")
                                 if audit.fold(s) in (3, 4)}
        self.prior.sets = {"suicune": [
            (50, {"surf", "rest", "sleeptalk", "icebeam"}),
            (50, {"surf", "rest", "sleeptalk", "toxic"}),
            (50, {"roar", "rest", "sleeptalk", "icebeam"}),
        ]}
        self.row = dict(species="suicune", level=50, x="surf", known=["surf"], seen=["surf"],
                        scores={"surf": [.2, 100], "icebeam": [.55, 100]},
                        truth=["surf", "rest", "sleeptalk", "icebeam"])

    def load(self, *domains):
        rows = self.root / "rows.jsonl"
        rows.write_text("".join(json.dumps(dict(
            domain=d, game=1, side=s, dev=False, team=next(iter(self.prior.signatures)),
            rows=[self.row] if s == 0 else [])) + "\n" for d in domains for s in (0, 1)))
        return audit.load([rows], self.prior)[0]

    def test_unknown_labels_are_not_negatives(self):
        data = self.load("blind", "random", "pbs")
        self.assertFalse(data["pbs"])
        row, = data["blind"]
        self.assertTrue(row.trigger and row.carried and not row.seen)
        self.assertEqual(row.p, .5)
        result = audit.evaluate([row], .8)
        self.assertGreater(result["half"]["delta_nll"]["mean"], 0)
        self.assertIsNone(result["half"]["delta_nll"]["ci95"])

    def test_inclusive_damage_threshold(self):
        for x, y in ((.2, .35), (.4893396439035385, .7340094658553077)):
            with self.subTest(x=x, y=y):
                self.row["scores"] = {"surf": [x, 100], "icebeam": [y, 100]}
                row, = self.load("blind", "random")["blind"]
                self.assertTrue(row.trigger)

    def test_called_move_is_already_known(self):
        self.row.update(known=["icebeam", "sleeptalk", "surf"],
                        seen=["icebeam", "sleeptalk", "surf", "rest"])
        self.assertFalse(self.load("pbs")["pbs"])

    def test_selected_but_interrupted_is_not_observed(self):
        for i in (0, 5):
            arms = {name: dict(choice="move surf", surf=name == "Roar")
                    for name in ("Ice Beam", "Toxic", "Roar")}
            (self.root / f"{i}.json").write_text(json.dumps(
                dict(id=i, target="Exeggutor", arms=arms)))
        result = audit.probe(self.root)["Exeggutor"]
        self.assertEqual(result["selected_surf"]["Ice Beam"], 2)
        self.assertEqual(result["observed_surf"]["Ice Beam"], 0)
        self.assertEqual(result["delta"], -.5)


if __name__ == "__main__":
    unittest.main()
