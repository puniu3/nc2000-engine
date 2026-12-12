"""Black-box tests for the offline extractor. All inputs and outputs are disposable."""

import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
CASTLE_LOG = ROOT / "crates/bot-cli/tests/fixtures/castle_live_v1/14_llog_final_win.html"
SHELL = ["Snorlax, L50, M", "Zapdos, L50", "Machamp, L50, M", "Cloyster, L50, M",
         "Gengar, L50, M", "Marowak, L50, M"]


def protocol(moves, side="p2"):
    other = "p1" if side == "p2" else "p2"
    lines = [f"|poke|{side}|{details}|item" for details in SHELL]
    lines += [f"|poke|{other}|{details}|item" for details in reversed(SHELL)]
    lines += [f"|switch|{side}a: Lax|{SHELL[0]}|",
              f"|switch|{other}a: Bone|{SHELL[-1]}|"]
    for turn, move in enumerate(moves, start=1):
        lines += [f"|turn|{turn}", f"|move|{side}a: Lax|{move}|{other}a: Bone"]
    return lines


def refuge(moves, rematch=False, timestamp="2026-12-01T10:00:00Z"):
    return {"log": "\n".join(protocol(moves)), "timestamp": timestamp,
            "rematch": rematch, "winner": "PLAYER"}


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class ExtractHumanMetaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = subprocess.run(
            ["cargo", "build", "-j1", "-p", "nc2000-bot-cli", "--example",
             "extract_human_meta", "--message-format=json"], cwd=ROOT, check=True,
            capture_output=True, text=True,
        )
        cls.binary = next(m["executable"] for m in map(json.loads, build.stdout.splitlines())
                          if m.get("executable") and m["target"]["name"] == "extract_human_meta")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.output = self.work / "out.json"

    def invoke(self, *args):
        return subprocess.run([self.binary, *args, "--out", self.output],
                              cwd=self.work, capture_output=True, text=True)

    def extract(self, *args):
        result = self.invoke(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(self.output.read_text())

    def extract_refuge(self, *rows):
        path = self.work / "refuge.jsonl"
        write_rows(path, rows)
        return self.extract("--refuge-jsonl", path)

    def ps_match(self, match_id, moves, side=0):
        root = self.work / "ps"
        write_rows(root / "decisions" / f"{match_id}.jsonl", [{
            "protocol_delta": protocol(moves, "p2" if side == 0 else "p1")
        }])
        return {"match_id": match_id, "side": side, "foe_token": "same-trainer", "result": "W"}

    def test_single_game_round_trip_preserves_partial_and_unseen_slots(self):
        art = self.extract_refuge(refuge(["Rest", "Curse"]))
        team, = art["observed_teams"]
        lax, *bench = team["mons"]
        self.assertEqual(lax["revealed_moves"], ["curse", "rest"])
        self.assertIsNone(lax["item"])
        self.assertTrue(all(not m["revealed_moves"] and m["item"] is None for m in bench))
        self.assertEqual(art["verified_sets"], [])

    def test_complete_game_verified_from_either_ps_seat(self):
        for side in [0, 1]:
            with self.subTest(side=side):
                row = self.ps_match("one", ["Rest", "Curse", "Earthquake", "Body Slam"], side)
                write_rows(self.work / "ps/matches.jsonl", [row])
                art = self.extract("--logs-dir", self.work)
                verified, = art["verified_sets"]
                self.assertEqual(verified["species"], "snorlax")
                self.assertEqual(verified["moves"], ["bodyslam", "curse", "earthquake", "rest"])

    def test_verified_sets_distinguish_an_empty_item_slot_from_an_unrevealed_item(self):
        held = refuge(["Curse", "Rest", "Earthquake", "Body Slam"])
        itemless = dict(held, log=held["log"].replace(f"|poke|p2|{SHELL[0]}|item",
                                                       f"|poke|p2|{SHELL[0]}|"))
        a = self.extract_refuge(held)
        b = self.extract_refuge(itemless)
        self.assertTrue(a["observed_teams"][0]["mons"][0]["has_item"])
        self.assertFalse(b["observed_teams"][0]["mons"][0]["has_item"])
        self.assertEqual(len(a["verified_sets"]), 1)
        self.assertEqual(len(b["verified_sets"]), 1)
        self.assertNotEqual(a["verified_sets"], b["verified_sets"],
                            "verified-set export erased the known empty slot")

    def test_unrelated_refuge_players_interleave_in_the_global_sheet(self):
        # Alice's two submissions straddle Bob's. The final rematch flag refers
        # to Alice's browser-local previous game. All three previews are identical.
        art = self.extract_refuge(refuge(["Body Slam"]), refuge(["Curse", "Rest"]),
                                  refuge(["Body Slam", "Earthquake"], rematch=True))
        self.assertEqual(art["stats"]["refuge_parsed"], 3)
        self.assertEqual([s["moves"] for s in art["verified_sets"]], [])

    def test_overlapping_moves_in_independent_sessions_do_not_verify_a_loadout(self):
        # Both sets have Rest. The other three reveals never coexisted on one set.
        art = self.extract_refuge(refuge(["Rest", "Curse", "Body Slam"]),
                                  refuge(["Rest", "Earthquake"]))
        self.assertEqual(art["stats"]["refuge_parsed"], 2)
        self.assertEqual([s["moves"] for s in art["verified_sets"]], [])

    def test_same_trainer_can_change_one_move_without_changing_the_shell(self):
        # A 3+1 disjoint split bypasses the per-slot two-move overlap check.
        rows = [self.ps_match("before", ["Curse", "Rest", "Body Slam"]),
                self.ps_match("after", ["Earthquake"])]
        write_rows(self.work / "ps/matches.jsonl", rows)
        art = self.extract("--logs-dir", self.work)
        self.assertEqual(art["stats"]["ps_parsed"], 2)
        self.assertEqual(len(art["observed_teams"]), 2, art["verified_sets"])

    def test_generic_and_typed_hidden_power_are_one_observed_move_slot(self):
        row = self.ps_match("hp", ["Rest", "Hidden Power", "Hidden Power Ice", "Reflect"])
        write_rows(self.work / "ps/matches.jsonl", [row])
        art = self.extract("--logs-dir", self.work)
        self.assertEqual(art["stats"]["ps_parsed"], 1)
        self.assertEqual([s["moves"] for s in art["verified_sets"]], [])

    def test_repeated_match_id_does_not_increase_evidence_weight(self):
        row = self.ps_match("same-game", ["Curse", "Rest", "Earthquake", "Body Slam"])
        write_rows(self.work / "ps/matches.jsonl", [row, row])
        art = self.extract("--logs-dir", self.work)
        verified, = art["verified_sets"]
        self.assertEqual(verified["games"], 1, "the same decisions file was replayed twice")

    def test_chronological_bounds_survive_unsorted_input(self):
        earlier = "2026-12-01T09:00:00Z"
        later = "2026-12-01T11:00:00Z"
        art = self.extract_refuge(refuge(["Rest"], timestamp=later),
                                  refuge(["Rest"], timestamp=earlier))
        team, = art["observed_teams"]
        self.assertEqual((team["first_ts"], team["last_ts"]), (earlier, later))

    def test_castle_side_metadata_must_agree_with_the_llog(self):
        root = self.work / "appliance/castle"
        (root / "llog").mkdir(parents=True)
        # Change an unused bench level to keep both sides outside the baseline pool,
        # so their different move reveals are visible in the output.
        html, changed = re.subn(r"(ゲンガ−[^<]*<B> LV\s+)50", r"\g<1>51", CASTLE_LOG.read_text())
        self.assertEqual(changed, 2)
        (root / "llog/game.html").write_text(html)
        row = {"match_id": "game", "side": 1, "foe": "nc2smoke1", "llog_file": "llog/game.html"}
        write_rows(root / "matches.jsonl", [row])
        good = self.extract("--logs-dir", self.work)
        self.assertEqual(good["stats"]["castle_appliance_parsed"], 1)
        self.assertEqual(len(good["observed_teams"]), 1)
        write_rows(root / "matches.jsonl", [dict(row, side=0)])
        result = self.invoke("--logs-dir", self.work)
        if result.returncode == 0:
            bad = json.loads(self.output.read_text())
            if bad["stats"]["castle_appliance_parsed"]:
                def reveals(artifact):
                    return [(m["species"], m["revealed_moves"])
                            for t in artifact["observed_teams"] for m in t["mons"] if m["revealed_moves"]]
                self.assertEqual(reveals(bad), reveals(good),
                                 "the named human is on p1, but p2 was harvested as the human")

    def test_unreadable_input_preserves_the_previous_artifact(self):
        previous = '{"format":"previous-good-artifact"}'
        self.output.write_text(previous)
        result = self.invoke("--refuge-jsonl", self.work / "missing.jsonl")
        self.assertEqual((result.returncode == 0, self.output.read_text() == previous),
                         (False, True), result.stderr)


if __name__ == "__main__":
    unittest.main()
