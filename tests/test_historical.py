import json
import unittest

from historical import import_opening as opening


class HistoricalOpeningTests(unittest.TestCase):
    def test_committed_coverage_and_provenance(self):
        rows = [json.loads(line) for line in opening.OUTPUT.read_text(encoding="utf-8").splitlines()]
        seats = {r["seat"]: r for r in rows if r["type"] == "seat"}
        items = [r for r in rows if r["type"] == "item"]
        self.assertEqual([seats[i]["character_id"] for i in range(1, 21)], list(opening.SEATS))
        self.assertEqual(len({(item["seat"], item["slot"]) for item in items}), 200)
        self.assertEqual(len(items), 200)
        self.assertEqual(
            {s["name"] for s in seats.values() if s["equipment_observation"] is None},
            {"Pottermonk", "Xirips", "Lørgok", "Revvez", "Nnogga", "Ragerbrown", "Acurielle"},
        )
        self.assertEqual(seats[5]["identity"], "inferred_from_hunter_hud_and_mother")
        for item in items:
            obs = seats[item["seat"]]["equipment_observation"]
            self.assertLess(opening.timestamp(obs["created_at"]), opening.CUTOFF)
        weapon = next(item for item in items if item["seat"] == 2 and item["slot"] == "mainhand")
        self.assertEqual((weapon["item_id"], weapon["bonuses"], weapon["enchants"]),
                         (163871, [5125, 1532, 4786], [5962]))

    def test_excludes_midnight_and_keeps_one_prior_set(self):
        def character(cid, at):
            return {"character": {"id": cid, "name": f"Test-{cid}", "class": {"name": "Monk"},
                                  "items": {"created_at": at, "item_level_equipped": 355,
                                            "item_level_total": 360, "artifact_traits": 20, "items": {}}}}

        def report(roster):
            return {"kill": {"defeatedAt": "2018-09-12T07:25:00Z",
                             "itemLevelEquippedAvg": 362.552}, "roster": roster}

        midnight = "2018-09-12T00:00:00Z"
        archived = "2018-09-10T12:00:00Z"
        cid = opening.SEATS[0]
        reports = {
            opening.OPENING: report([character(i, midnight) for i in opening.SEATS if i != opening.GINGI]),
            opening.GINGI_LINK: report([character(opening.GINGI, midnight)]),
            ("heroic", "taloc"): report([character(cid, "2018-09-07T10:00:00Z")]),
            ("normal", "taloc"): report([character(cid, archived)]),
        }
        seats = [r for r in opening.build(reports) if r["type"] == "seat"]
        self.assertEqual(seats[0]["equipment_observation"]["created_at"], archived)
        self.assertTrue(all(s["equipment_observation"] is None for s in seats[1:]))


if __name__ == "__main__":
    unittest.main()
