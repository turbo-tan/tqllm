"""tqChat model picker: lists the models of the server the page came from, sends the chosen one as `model`."""
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

PAGE = (Path(__file__).resolve().parents[1] / "tools" / "serve" / "chat.html").read_text()


def fn(name, prefix=""):
    return re.search(r"^%sfunction %s\(.*?^}\n" % (prefix, name), PAGE, re.S | re.M).group(0)


@unittest.skipUnless(shutil.which("node"), "node not installed")
class ModelPickerTest(unittest.TestCase):
    def node(self, code):
        r = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=20)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)

    def test_options_and_fallback(self):
        out = self.node(fn("switchOptions") + """
console.log(JSON.stringify([switchOptions(['a','b'],'b'), switchOptions(['a'],'gone').selected, switchOptions([],'x')]));""")
        self.assertEqual(out[0], {"options": [{"value": "a", "label": "a"}, {"value": "b", "label": "b"}], "selected": "b"})
        self.assertEqual(out[1], "a")  # an unknown stored model falls back to the first, never sent
        self.assertEqual(out[2], {"options": [], "selected": ""})

    def test_chosen_model_is_sent_and_default_is_not(self):
        code = ("const state={config:{generation:{temperature:'0.5',top_p:'',top_k:'',min_p:'',repeat_penalty:'',max_tokens:'',seed:''},model:''}};\n"
                + fn("buildGenerationParams")
                + "\nconst a=buildGenerationParams();state.config.model='qwen-9b';const b=buildGenerationParams();console.log(JSON.stringify([a,b]));")
        self.assertEqual(self.node(code), [{"temperature": 0.5}, {"temperature": 0.5, "model": "qwen-9b"}])

    def test_picker_hidden_for_a_single_model(self):
        self.assertIn("sel.hidden = ids.length < 2;", PAGE)


if __name__ == "__main__":
    unittest.main()
