import json
from pathlib import Path
import shutil
import subprocess
import unittest

from cadbench import followup10 as f

# Synthetic fixtures only. No participant data is distributed.
ROW = dict(
    study="followup10-v1",
    writer="B01",
    private_evaluation=True,
    answers=dict(
        position="Decrease it by 5 mm",
        size="Set its diameter to 9.5 mm",
        midpoint="Link window x to halfway between hole x and boss x",
    ),
)


class PrivateFollowups(unittest.TestCase):
    def test_permission_and_complete_groups(self):
        for rows in (
            [],
            [ROW, ROW],
            [ROW | dict(private_evaluation=1)],
            [ROW | dict(answers={})],
            [ROW | dict(writer="")],
        ):
            with self.assertRaises(ValueError):
                f.validate(rows)

    def test_independent_context_and_no_text_in_aggregate(self):
        other = ROW | dict(
            writer="B02",
            answers=dict(
                position="Set hole y to -12 mm",
                size="Set diameter to 9.5 mm",
                midpoint="I am unsure",
            ),
        )
        result = f.score([ROW, other])
        self.assertEqual(result["all_three_exact"], 1)
        for key, outcome in zip(f.TARGETS, ["wrong_edit", "ask", "refused"], strict=True):
            self.assertEqual(result["by_target"][key], {"exact": 1, outcome: 1})
        self.assertNotIn("B01", json.dumps(result))
        self.assertNotIn("Decrease", json.dumps(result))

    @unittest.skipUnless(shutil.which("node"), "Node needed for offline form")
    def test_download_schema(self):
        html = (Path(__file__).resolve().parents[1] / "scripts/followup10.html").read_text()
        script = html.split("<script>")[1].split("</script>")[0]
        fields = ROW["answers"] | dict(writer="B01", consent="on")
        js = (
            "const document={getElementById:()=>({})};"
            + script
            + "console.log(JSON.stringify(record(new Map(Object.entries("
            + json.dumps(fields)
            + ")))))"
        )
        row = json.loads(subprocess.check_output(["node", "-"], input=js, text=True))
        self.assertEqual(row, ROW)
        f.validate([row])
