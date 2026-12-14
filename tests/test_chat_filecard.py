"""tqChat html file card + reply status chip helpers: runs the real functions from chat.html in node."""
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

PAGE = (Path(__file__).resolve().parents[1] / "tools" / "serve" / "chat.html").read_text()
NAMES = ["htmlDocTitle", "htmlFileName", "htmlFileSub", "chipModelName", "formatTtft", "formatTelemetryPill"]


def extract(name):
    m = re.search(r"^(async )?function %s\(.*?^}\n" % name, PAGE, re.S | re.M)
    assert m, name
    return m.group(0)


HARNESS = """
const num = (v, d = 0) => Number.isFinite(v) ? v.toLocaleString('en-US', {maximumFractionDigits: d, minimumFractionDigits: d}) : '--';
%s
const out = {};
out.titleTag = htmlDocTitle('<!doctype html><html><head><title> Snow &amp; Lights </title></head><body><h1>H</h1></body></html>');
out.titleH1 = htmlDocTitle('<html><body><h1 class="x">Advent <b>Calendar</b></h1></body></html>');
out.titleEmptyTag = htmlDocTitle('<title>  </title><h1>Fallback</h1>');
out.titleNone = htmlDocTitle('<div>no heading</div>');
out.titleNumeric = htmlDocTitle('<title>Snow &#x2744; &#169; 2026</title>');
out.titleSkipsHidden = htmlDocTitle('<!-- <title>Old</title> --><script>var t = "<h1>Fake</h1>";</script><h1>Real</h1>');
out.titleUnclosedComment = htmlDocTitle('<h1>Top</h1><!-- <title>never</title>');
out.nameTitle = htmlFileName('Snow & Lights');
out.namePage = htmlFileName('page.html');
out.nameOdd = htmlFileName('***');
out.nameLong = htmlFileName('a'.repeat(59) + ' bcd');
out.sub = htmlFileSub('a'.repeat(2048) + '\\nb\\nc', 'done');
out.subOne = htmlFileSub('<p>x</p>', 'done');
out.subWriting = htmlFileSub('<html>\\n<body>\\n', 'writing');
out.subWritingMid = htmlFileSub('<html>\\n<bo', 'writing');
out.subIncomplete = htmlFileSub('<html>\\n<body>\\n', 'incomplete');
out.subMb = htmlFileSub('a'.repeat(3 * 1048576), 'done');
out.modelPath = chipModelName({model: ' org/Qwen3.8-27B-TQ_L '});
out.modelNone = chipModelName({});
out.pill = formatTelemetryPill({tokPerSec: 111.2, ttftMs: 420, promptTokens: 131072, completionTokens: 16,
                                drafted: 20, draftAccepted: 16, elapsedMs: 4210, model: 'tqllm'});
out.pillEmpty = formatTelemetryPill({elapsedMs: 100});
console.log(JSON.stringify(out));
"""


@unittest.skipUnless(shutil.which("node"), "node not installed")
class ChatFileCardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = HARNESS % "\n".join(extract(n) for n in NAMES)
        proc = subprocess.run(["node", "-e", src], capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, proc.stderr
        cls.out = json.loads(proc.stdout)

    def test_title_prefers_title_tag_then_h1_then_page_html(self):
        self.assertEqual(self.out["titleTag"], "Snow & Lights")
        self.assertEqual(self.out["titleH1"], "Advent Calendar")
        self.assertEqual(self.out["titleEmptyTag"], "Fallback")
        self.assertEqual(self.out["titleNone"], "page.html")

    def test_title_decodes_numeric_entities_and_skips_comments_and_scripts(self):
        self.assertEqual(self.out["titleNumeric"], "Snow \u2744 \u00a9 2026")
        self.assertEqual(self.out["titleSkipsHidden"], "Real")
        self.assertEqual(self.out["titleUnclosedComment"], "Top")

    def test_download_name_is_a_slug_of_the_title(self):
        self.assertEqual(self.out["nameTitle"], "snow-lights.html")
        self.assertEqual(self.out["namePage"], "page.html")
        self.assertEqual(self.out["nameOdd"], "page.html")
        self.assertEqual(self.out["nameLong"], "a" * 59 + ".html")

    def test_sub_line_shows_size_and_lines_or_writing_state(self):
        self.assertEqual(self.out["sub"], "2.0 KB . 3 lines")
        self.assertEqual(self.out["subOne"], "0.1 KB . 1 line")
        # the empty tail after the last newline of a streamed buffer is not counted
        self.assertEqual(self.out["subWriting"], "writing... 2 lines")
        self.assertEqual(self.out["subWritingMid"], "writing... 2 lines")
        self.assertEqual(self.out["subIncomplete"], "incomplete . 0.1 KB . 2 lines")
        self.assertEqual(self.out["subMb"], "3.0 MB . 1 line")

    def test_chip_model_name_is_shown_as_reported(self):
        self.assertEqual(self.out["modelPath"], "org/Qwen3.8-27B-TQ_L")
        self.assertEqual(self.out["modelNone"], "")

    def test_status_chip_text_from_sample_telemetry(self):
        self.assertEqual(self.out["pill"], "111.2 tok/s . TTFT 420 ms . 131.1K in / 16 out . draft 80% . total 4.21 s")
        # time alone (no telemetry from the server) shows no chip
        self.assertEqual(self.out["pillEmpty"], "")


if __name__ == "__main__":
    unittest.main()
