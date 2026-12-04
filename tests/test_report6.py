import importlib.util
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from tests.test_unified_review import STUB

ROOT = Path(__file__).resolve().parents[1]


class Explorer(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node required to exercise offline report")
    def test_filters_and_evidence(self):
        spec = importlib.util.spec_from_file_location("report6", ROOT / "scripts/gen6-report.py")
        report = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(report)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "report.html"
            report.render(output)
            js = output.read_text().split("<script>")[1].split("</script>")[0]
        check = """
        assert.equal(d.rows.length,1153+72+24);
        $('search').value='';$('suite').value='historical';$('filter').value='learned';show();
        assert.equal($('rows').children.length,9);
        $('filter').value='silent';show();assert.equal($('rows').children.length,3);
        $('suite').value='independent';$('filter').value='wrong';show();assert.equal($('rows').children.length,4);
        $('suite').value='frames';$('filter').value='whole';show();assert.equal($('rows').children.length,20);
        $('next').onclick();assert.equal($('rows').children.length,12);
        $('search').value='missing word xyz';$('search').oninput();assert.equal($('rows').children.length,0);
        """
        result = subprocess.run(
            ["node", "-"],
            input=STUB.replace("({tag,children:", "({tag,value:'',children:") + js + check,
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-1000:])
