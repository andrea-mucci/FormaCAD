import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from formacad.eval import real
from formacad.inspect import training_pool as pool


def row(i, role="training"):
    token = f"private_{i}"
    return dict(
        split="train",
        mesh=dict(normalized_sha256=token),
        provenance=dict(
            creator_id=token,
            creator_credit=token,
            project_id=token,
            family_id=token,
            asset_id=token,
            source=token,
            sha256=token,
            intended_use=role,
            split="train",
            status="reviewed",
            parent_asset_ids=[],
            units="mm",
            rights=dict(
                license="MIT",
                acquisition="allow",
                local_training="allow",
                redistribution="deny",
                weight_release="deny",
            ),
        ),
    )


class PoolTests(unittest.TestCase):
    def test_aggregate_only_and_concentration(self):
        rows = [row(i) for i in range(7)] + [row(7, "evaluation_only"), row(8, None)]
        for item in rows[:6]:
            item["provenance"]["creator_credit"] = "private_group"
        rows[0]["provenance"].update(units="private_unknown", scale_verified=False)
        rows[1]["provenance"].update(units="m", scale_verified=True)
        summary = pool.audit(rows, {"private_0"}, {"private_7"})
        self.assertNotIn("private_", json.dumps(summary))
        self.assertEqual(summary["evaluation_with_legacy_train_tag"], 1)
        screened = summary["screened"]
        self.assertEqual(screened["units_other_or_missing"], 1)
        self.assertEqual(screened["scale_unspecified"], 5)
        self.assertEqual(screened["effective_groups"], 49 / 37)
        self.assertEqual(screened["cap_five_scenario"]["meshes"], 6)
        self.assertEqual(summary["screened_unused"]["meshes"], 6)

    def test_reject_overlap_alias_chain_missing_rights_and_duplicates(self):
        for issue in ("alias", "family", "rights", "duplicate", "unknown", "role"):
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                rows = [row(0), row(1), row(2, "evaluation_only")]
                if issue == "alias":
                    rows[1]["provenance"].update(
                        creator_id="private_0", creator_credit=" PRIVATE_2 "
                    )
                elif issue == "family":
                    rows[0]["provenance"]["family_id"] = "private_2"
                elif issue == "rights":
                    del rows[0]["provenance"]["rights"]["local_training"]
                elif issue == "duplicate":
                    rows.append(row(0))
                elif issue == "unknown":
                    del rows[0]["provenance"]["creator_id"]
                else:
                    rows[0]["provenance"]["intended_use"] = "evaluation_only"
                pool.audit(rows, {"private_0"}, {"private_2"})

    def test_replay_and_redacted_refusal_after_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [row(0)] + [row(i, "evaluation_only") for i in range(1, 201)]
            index = root / "index.jsonl"
            index.write_text("\n".join(map(json.dumps, rows)))
            listing = root / "private_list"
            listing.write_text(str(root))
            release = root / "private_release"
            real.write(release, dict(rows=[dict(key="private_0")]))
            standing = root / "private_standing"
            real.freeze(listing, [release], standing)
            self.assertEqual(
                pool.run(listing, [release], standing)["standing_evaluation_checked"], 200
            )
            release.write_text(release.read_text() + " ")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
                pool.main(
                    [
                        "--index-list",
                        str(listing),
                        "--training",
                        str(release),
                        "--standing",
                        str(standing),
                    ]
                )
            self.assertNotIn("private_", stderr.getvalue())
            self.assertNotIn(tmp, stderr.getvalue())
