"""Every virtual of Engine is passed on by LockstepEngine (--split layer), or listed here with the reason why not.

A virtual that is missing in the wrapper compiles and silently answers with the base class default.
"""
import re
import unittest
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1] / "src" / "engine"

NOT_FORWARDED = {
    "spec_prefill_begin": "has_chunked_prefill() is false on a split engine",
    "spec_prefill_step": "has_chunked_prefill() is false on a split engine",
    "spec_cut": "only engines without a layer split end an answer early",
    "share_kept": "kept prompts are not shared between slots on a split engine: false, the prompt is read again",
    "prefill_ahead": "false: nothing is read ahead",
    "conversation_states": "conversation states live on one GPU",
    "readouts": "readouts are refused on a split engine",
    "set_prompt_cache": "set by the engine's builder before it is wrapped",
    "set_tree": "set by the engine's builder before it is wrapped",
    "weight_view": "a rank holds only its own layers",
}


def class_body(text, name):
    m = re.search(r"^(?:class|struct) %s\b[^;{]*\{" % name, text, re.M)
    return text[m.end():text.index("\n};", m.end())]


def without_comments(text):
    return re.sub(r"//[^\n]*", "", text)


class LockstepForwarding(unittest.TestCase):
    def setUp(self):
        engine = without_comments((ENGINE / "engine.hpp").read_text())
        wrapper = without_comments((ENGINE / "lockstep.hpp").read_text())
        self.virtuals = set(re.findall(r"virtual [^;{=]*?\b(\w+)\(", class_body(engine, "Engine"))) - {"Engine"}
        self.forwarded = set(re.findall(r"\b(\w+)\([^;{}]*\)[^;{}()]*\boverride\b", class_body(wrapper, "LockstepEngine")))

    def test_the_parser_sees_the_interface(self):
        self.assertGreater(len(self.virtuals), 40)
        self.assertLessEqual({"step", "spec_begin", "memory_report", "context"}, self.virtuals & self.forwarded)

    def test_every_virtual_is_forwarded_or_explained(self):
        self.assertEqual(sorted(self.virtuals - self.forwarded - set(NOT_FORWARDED)), [])

    def test_no_stale_entries(self):
        self.assertEqual(sorted(set(NOT_FORWARDED) - (self.virtuals - self.forwarded)), [])


if __name__ == "__main__":
    unittest.main()
