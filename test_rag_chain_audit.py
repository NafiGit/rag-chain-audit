import contextlib
import io
import json
import os
import re
import tempfile
import unittest

import rag_chain_audit as rca

HERE = os.path.dirname(os.path.abspath(__file__))


def cand(cid, score, entities=(), text=""):
    return {"id": cid, "score": score, "text": text, "entities": list(entities)}


def bridge_question(**extra):
    """Gold = a (names the question's entity) + b (bridge) + c (bridge's bridge)."""
    q = {"id": "q", "question": "Which river runs through the birthplace of the architect of Halvard Tower?",
         "gold_ids": ["a", "b", "c"],
         "candidates": [
             cand("a", 0.9, ["Halvard Tower", "Ione Marsk"]),
             cand("x1", 0.8, ["Halvard Tower"]),
             cand("x2", 0.7, ["Halvard Tower"]),
             cand("b", 0.3, ["Ione Marsk", "Teller Bay"]),
             cand("c", 0.2, ["Teller Bay", "Orrin River"]),
             cand("noise", 0.05),
         ]}
    q.update(extra)
    return q


def run(q, **kw):
    _, qs = rca.normalize_text(json.dumps({"questions": [q]}))
    return rca.audit(qs, **kw)["questions"][0]


class AuditTests(unittest.TestCase):
    def test_baseline_cuts_bridge(self):
        r = run(bridge_question(), k=3)
        self.assertEqual(r["baseline"]["ids"], ["a", "x1", "x2"])
        self.assertFalse(r["baseline"]["chain_complete"])
        self.assertAlmostEqual(r["baseline"]["gold_recall"], 1 / 3)

    def test_set_selection_rescues_bridge(self):
        r = run(bridge_question(), k=3)
        self.assertEqual(r["set_selection"]["ids"], ["a", "b", "c"])
        self.assertEqual(r["rescued"], ["b", "c"])
        self.assertEqual(r["lost"], [])
        self.assertTrue(r["set_selection"]["chain_complete"])

    def test_question_named_entity_is_not_a_bridge(self):
        # x1 shares "Halvard Tower" with a, but the question names it, so no link.
        r = run(bridge_question(), k=3)
        trace = {t["id"]: t for t in r["set_selection"]["trace"]}
        self.assertEqual(trace["b"]["bridge_entities"], ["ione marsk"])
        if "x1" in trace:
            self.assertEqual(trace["x1"]["link"], 0.0)

    def test_no_gold_is_unlabelled_and_excluded(self):
        q = bridge_question(gold_ids=[])
        r = run(q, k=3)
        self.assertFalse(r["labelled"])
        self.assertIsNone(r["baseline"]["chain_complete"])
        agg = rca.aggregate([r])
        self.assertEqual(agg["labelled"], 0)
        # missing key behaves the same
        del q["gold_ids"]
        self.assertFalse(run(q, k=3)["labelled"])

    def test_k_larger_than_candidates(self):
        r = run(bridge_question(), k=50)
        self.assertEqual(r["k"], 6)
        self.assertEqual(sorted(r["baseline"]["ids"]), sorted(r["set_selection"]["ids"]))
        self.assertTrue(r["baseline"]["chain_complete"])

    def test_duplicate_candidate_ids_merge_with_warning(self):
        q = bridge_question()
        q["candidates"].append(cand("b", 0.95, ["Extra"]))
        r = run(q, k=3)
        self.assertEqual(r["n_candidates"], 6)
        self.assertIn("b", r["baseline"]["ids"])         # highest score kept
        self.assertTrue(any("duplicate" in w for w in r["warnings"]))

    def test_duplicate_question_ids_rejected(self):
        with self.assertRaisesRegex(rca.InputError, "duplicate question id"):
            rca.normalize_text(json.dumps({"questions": [bridge_question(), bridge_question()]}))

    def test_gold_missing_from_candidates_counts_against_recall(self):
        r = run(bridge_question(gold_ids=["a", "ghost"]), k=3)
        self.assertEqual(r["gold_not_in_candidates"], ["ghost"])
        self.assertFalse(r["set_selection"]["chain_complete"])
        self.assertAlmostEqual(r["set_selection"]["gold_recall"], 0.5)

    def test_jsonl_matches_json(self):
        q1, q2 = bridge_question(id="one"), bridge_question(id="two")
        jsonl = json.dumps(q1) + "\n\n" + json.dumps(q2) + "\n"
        _, from_lines = rca.normalize_text(jsonl)
        _, from_json = rca.normalize_text(json.dumps({"questions": [q1, q2]}))
        a = rca.audit(from_lines, k=3)
        b = rca.audit(from_json, k=3)
        self.assertEqual(a, b)
        self.assertEqual([r["id"] for r in a["questions"]], ["one", "two"])

    def test_single_line_jsonl_question(self):
        _, qs = rca.normalize_text(json.dumps(bridge_question()))
        self.assertEqual(len(qs), 1)

    def test_deterministic_and_tiebreak(self):
        q = {"id": "t", "question": "anything", "gold_ids": ["b"],
             "candidates": [cand("c", 0.5), cand("a", 0.5), cand("b", 0.5), cand("d", 0.5)]}
        first = run(q, k=2)
        for _ in range(5):
            self.assertEqual(run(q, k=2), first)
        self.assertEqual(first["baseline"]["ids"], ["a", "b"])      # equal score -> id order

    def test_zero_weights_reproduce_baseline(self):
        for k in (1, 2, 3, 4):
            r = run(bridge_question(), k=k, link_weight=0, coverage_weight=0)
            self.assertEqual(r["set_selection"]["ids"], r["baseline"]["ids"])
            self.assertEqual(r["rescued"], [])

    def test_sample_file_shows_rescue_and_a_non_help(self):
        report = rca.audit_file(os.path.join(HERE, "sample.json"))
        by = {r["id"]: r for r in report["questions"]}
        self.assertGreaterEqual(sum(1 for r in by.values() if r["rescued"]), 3)
        self.assertTrue(by["suite_instrument"]["rescued"] == [])
        self.assertFalse(by["suite_instrument"]["set_selection"]["chain_complete"])
        self.assertGreater(report["aggregate"]["chain_completion_delta_points"], 0)

    def test_html_embedded_sample_matches_sample_json(self):
        with open(os.path.join(HERE, "index.html"), encoding="utf-8") as fh:
            html = fh.read()
        m = re.search(r'<script id="sample-data" type="application/json">(.*?)</script>', html, re.S)
        self.assertIsNotNone(m, "index.html is missing the embedded sample")
        with open(os.path.join(HERE, "sample.json"), encoding="utf-8") as fh:
            self.assertEqual(json.loads(m.group(1)), json.load(fh))


class MalformedInputTests(unittest.TestCase):
    def bad(self, text, pattern):
        with self.assertRaisesRegex(rca.InputError, pattern):
            rca.normalize_text(text)

    def test_malformed_variants(self):
        self.bad("", "empty")
        self.bad("{not json", "not valid JSON")
        self.bad('{"foo": 1}', "questions")
        self.bad('{"questions": []}', "no questions")
        self.bad('{"questions": [{"id": "x"}]}', "candidates")
        self.bad('{"questions": [{"id": "x", "candidates": [{"id": "a", "score": "hi"}]}]}', "numeric")
        self.bad('{"questions": [{"id": "x", "candidates": [{"score": 1}]}]}', '"id"')
        self.bad('{"questions": [{"id": "x", "candidates": [{"id": "a", "score": 1, "entities": "bob"}]}]}',
                 "entities")
        self.bad('{"k": 0, "questions": [{"id": "x", "candidates": [{"id": "a", "score": 1}]}]}', "positive")

    def test_cli_exit_codes(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            fh.write("{broken")
            path = fh.name
        try:
            err, out = io.StringIO(), io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
                self.assertEqual(rca.main(["audit", path]), 2)
                self.assertEqual(rca.main(["audit", path + ".missing"]), 2)
            self.assertIn("error:", err.getvalue())
            self.assertEqual(out.getvalue(), "")
        finally:
            os.unlink(path)

    def test_cli_demo_and_json(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(rca.main(["demo"]), 0)
        self.assertIn("DEMO DATA", out.getvalue())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(rca.main(["demo", "--json", "--k", "2", "--link-weight", "0",
                                       "--coverage-weight", "0"]), 0)
        data = json.loads(out.getvalue())
        self.assertEqual(data["aggregate"]["rescued_gold_total"], 0)


if __name__ == "__main__":
    unittest.main()
