"""Every virtual of Engine is passed on by LockstepEngine (--split layer), or listed here with the reason why not.

A virtual that is missing in the wrapper compiles and silently answers with the base class default. Overloads count one by one.
"""
import re
import unittest
from collections import Counter
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1] / "src" / "engine"

NOT_FORWARDED = {
    "set_step_graphs": "a switch for tests of one-GPU engines; both ways give the same bits, so no rank has to follow",
    "chunked_prefill": "a split engine reads the whole prompt in spec_begin",
    "spec_cut": "only engines without a layer split end an answer early",
    "share_kept": "kept prompts are not shared between slots on a split engine: false, the prompt is read again",
    "prefill_ahead": "false: nothing is read ahead",
    "conversation_states": "conversation states live on one GPU",
    "readouts": "readouts are refused on a split engine",
    "supports_constraint": "false: a grammar is refused on a split engine (HTTP 400)",
    "set_constraint": "the base class refuses a grammar and ignores none",
    "weight_views": "a rank holds only its own layers",
    "mongrel_kv_injector": "MongrelKV page injection runs on single-GPU engines only; split engines fail closed",
}


def class_body(text, name):
    m = re.search(r"^(?:class|struct) %s\b[^;{]*\{" % name, text, re.M)
    return text[m.end():text.index("\n};", m.end())]


def without_comments(text):
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)


class LockstepForwarding(unittest.TestCase):
    def setUp(self):
        engine = without_comments((ENGINE / "engine.hpp").read_text())
        wrapper = without_comments((ENGINE / "lockstep.hpp").read_text())
        self.virtuals = Counter(re.findall(r"virtual [^;{=~]*?\b(\w+)\(", class_body(engine, "Engine")))
        self.forwarded = Counter(re.findall(r"(?<!~)\b(\w+)\([^;{}]*\)[^;{}()]*\boverride\b", class_body(wrapper, "LockstepEngine")))

    def test_the_parser_sees_the_interface(self):
        self.assertGreater(self.virtuals.total(), 40)
        self.assertLessEqual({"step", "spec_begin", "memory_report", "context"}, set(self.virtuals & self.forwarded))
        self.assertEqual((self.virtuals["prefix_reuse"], self.forwarded["prefix_reuse"]), (2, 2))
        self.assertNotIn("LockstepEngine", self.forwarded)

    def test_every_virtual_is_forwarded_or_explained(self):
        self.assertEqual(sorted(set(self.virtuals - self.forwarded) - set(NOT_FORWARDED)), [])

    def test_no_stale_entries(self):
        self.assertEqual(sorted(set(NOT_FORWARDED) - set(self.virtuals - self.forwarded)), [])


if __name__ == "__main__":
    unittest.main()
