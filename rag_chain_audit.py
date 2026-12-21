#!/usr/bin/env python3
"""rag-chain-audit: audit multi-hop RAG retrieval logs for cut bridge passages.

Top-k retrieval scores each passage alone. A passage that completes an evidence
chain often links only through a bridge entity the question never names, so its
score is low and it falls below the cut. This tool re-selects the top-k *as a
set* using entity links and reports which gold passages the set selector rescues
or loses compared with plain top-k.

Stdlib only. Entity extraction is NOT done here: each candidate carries its own
"entities" list (from your NER / KG / metadata).

Usage:
    python3 rag_chain_audit.py audit input.json [--k 5] [--json]
                               [--link-weight X] [--coverage-weight Y]
    python3 rag_chain_audit.py demo
"""
import argparse
import json
import math
import os
import re
import sys

DEFAULT_K = 5
DEFAULT_LINK_WEIGHT = 0.7
DEFAULT_COVERAGE_WEIGHT = 0.3

STOPWORDS = frozenset(
    "the a an and or of in on at to for from by with as is are was were be been "
    "which what who whom whose when where why how that this these those it its "
    "do does did has have had than then there their they he she his her not no "
    "into about over under after before also can could would should".split()
)


class InputError(ValueError):
    """Raised for malformed input; the CLI turns it into exit code 2."""


# --------------------------------------------------------------------------
# Parsing and validation
# --------------------------------------------------------------------------

def parse_text(text):
    """Parse JSON (object or list) or JSONL text into (file_k, raw_questions)."""
    text = text.strip()
    if not text:
        raise InputError("input is empty")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as whole_err:
        # Not one JSON document: try JSONL (one question object per line).
        data = []
        for n, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError:
                raise InputError(
                    f"not valid JSON ({whole_err}) and not valid JSONL "
                    f"(line {n} failed to parse)") from None
    file_k = None
    if isinstance(data, dict):
        if "questions" in data:
            file_k = data.get("k")
            data = data["questions"]
        elif "candidates" in data:   # a single bare question object
            data = [data]
        else:
            raise InputError('top-level object needs a "questions" list')
    if not isinstance(data, list):
        raise InputError("expected an object with a questions list, or a list of questions")
    if not data:
        raise InputError("no questions in input")
    if file_k is not None:
        file_k = _check_k(file_k, 'top-level "k"')
    return file_k, data


def _check_k(value, where):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise InputError(f"{where} must be a positive integer, got {value!r}")
    return value


def tokens(text):
    """Lowercase content words (stopwords and 1-2 char tokens dropped)."""
    return {t for t in re.findall(r"[a-z0-9]+", text.lower())
            if len(t) > 2 and t not in STOPWORDS}


def normalize_question(raw, index):
    """Validate one raw question dict and return a normalised copy.

    Duplicate candidate ids inside a question are merged (highest score kept,
    entities unioned) and noted in "warnings"; duplicate question ids are an
    error because results would be ambiguous.
    """
    where = f"questions[{index}]"
    if not isinstance(raw, dict):
        raise InputError(f"{where} must be an object")
    qid = raw.get("id", f"q{index + 1}")
    if not isinstance(qid, (str, int)) or isinstance(qid, bool):
        raise InputError(f"{where}.id must be a string or integer")
    qid = str(qid)
    where = f"question {qid!r}"
    question = raw.get("question", "")
    if not isinstance(question, str):
        raise InputError(f"{where}: \"question\" must be a string")
    gold = raw.get("gold_ids", [])
    if gold is None:
        gold = []
    if not isinstance(gold, list):
        raise InputError(f"{where}: \"gold_ids\" must be a list")
    gold = list(dict.fromkeys(str(g) for g in gold))   # unique, keep order
    cands_raw = raw.get("candidates")
    if not isinstance(cands_raw, list) or not cands_raw:
        raise InputError(f'{where}: "candidates" must be a non-empty list')

    warnings = []
    by_id = {}
    for j, c in enumerate(cands_raw):
        cw = f"{where}, candidates[{j}]"
        if not isinstance(c, dict):
            raise InputError(f"{cw} must be an object")
        if "id" not in c or isinstance(c["id"], (bool, list, dict)) or c["id"] is None:
            raise InputError(f'{cw} needs an "id" (string or integer)')
        cid = str(c["id"])
        score = c.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise InputError(f'{cw} (id {cid!r}) needs a finite numeric "score"')
        ents = c.get("entities", [])
        if ents is None:
            ents = []
        if not isinstance(ents, list) or not all(isinstance(e, str) for e in ents):
            raise InputError(f'{cw} (id {cid!r}): "entities" must be a list of strings')
        text = c.get("text", "")
        if not isinstance(text, str):
            raise InputError(f'{cw} (id {cid!r}): "text" must be a string')
        if cid in by_id:
            prev = by_id[cid]
            warnings.append(f"duplicate candidate id {cid!r}: kept highest score, merged entities")
            if score > prev["score"]:
                prev["score"], prev["text"] = float(score), text or prev["text"]
            prev["entities"] = list(dict.fromkeys(prev["entities"] + ents))
        else:
            by_id[cid] = {"id": cid, "text": text, "score": float(score),
                          "entities": list(dict.fromkeys(ents))}

    q = {"id": qid, "question": question, "gold": gold,
         "candidates": list(by_id.values()), "warnings": warnings, "k": None}
    if "k" in raw and raw["k"] is not None:
        q["k"] = _check_k(raw["k"], f'{where}: "k"')
    return q


def load_questions(path):
    """Read a file and return (file_k, [normalised questions])."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
    except OSError as err:
        raise InputError(f"cannot read {path}: {err.strerror or err}") from None
    return normalize_text(text)


def normalize_text(text):
    file_k, raw = parse_text(text)
    questions = [normalize_question(r, i) for i, r in enumerate(raw)]
    seen = set()
    for q in questions:
        if q["id"] in seen:
            raise InputError(f"duplicate question id {q['id']!r}")
        seen.add(q["id"])
    return file_k, questions


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------

def _clean(entity):
    return " ".join(entity.lower().split())


def _named_in(entity, question_lower):
    """True if the (lowercased) entity appears as a whole phrase in the question."""
    return re.search(r"(?<!\w)" + re.escape(entity) + r"(?!\w)", question_lower) is not None


def baseline_select(candidates, k):
    """Plain top-k by score; ties broken by id so the result is deterministic."""
    ranked = sorted(candidates, key=lambda c: (-c["score"], c["id"]))
    return [c["id"] for c in ranked[:k]]


def set_select(question, candidates, k, link_weight, coverage_weight):
    """Greedy set selection. Returns (selected_ids, trace).

    Each step picks the remaining passage with the largest

        gain = relevance + link_weight * link + coverage_weight * coverage

    relevance: score min-max scaled to 0..1 within this question's candidates
               (monotone in score, so weights 0/0 reproduce the baseline).
    link:      1 if the passage shares at least one entity with an already
               selected passage AND that shared entity is not named in the
               question (a "bridge" entity), else 0. Entities the question
               already names give every on-topic passage a link, so they are
               not evidence of a chain.
    coverage:  share of the passage's items not yet covered by the selected set.
               Items = its entities plus the question terms its text contains.

    Ties: higher score, then smaller id.
    """
    q_lower = question.lower()
    q_terms = tokens(question)
    scores = [c["score"] for c in candidates]
    lo, hi = min(scores), max(scores)

    info = {}
    for c in candidates:
        ents = {_clean(e) for e in c["entities"] if e.strip()}
        items = ents | (q_terms & tokens(c["text"]))
        rel = 1.0 if hi == lo else (c["score"] - lo) / (hi - lo)
        info[c["id"]] = {"c": c, "ents": ents, "items": items, "rel": rel}

    remaining = list(candidates)
    selected, trace = [], []
    sel_ents, covered = set(), set()
    while remaining and len(selected) < k:
        best = None
        for c in remaining:
            d = info[c["id"]]
            bridge = sorted(e for e in d["ents"] & sel_ents if not _named_in(e, q_lower))
            link = 1.0 if bridge else 0.0
            cov = len(d["items"] - covered) / len(d["items"]) if d["items"] else 0.0
            gain = d["rel"] + link_weight * link + coverage_weight * cov
            # round() so float noise cannot flip a tie; then score, then id
            key = (-round(gain, 12), -c["score"], c["id"])
            if best is None or key < best[0]:
                best = (key, c, d, bridge, link, cov, gain)
        _, c, d, bridge, link, cov, gain = best
        remaining.remove(c)
        selected.append(c["id"])
        sel_ents |= d["ents"]
        covered |= d["items"]
        trace.append({"id": c["id"], "relevance": round(d["rel"], 4),
                      "link": link, "coverage": round(cov, 4),
                      "gain": round(gain, 4), "bridge_entities": bridge})
    return selected, trace


# --------------------------------------------------------------------------
# Audit
# --------------------------------------------------------------------------

def _chain_stats(selected_ids, gold):
    """Gold bookkeeping for one selection. None values when there is no gold."""
    if not gold:
        return {"gold_found": [], "chain_complete": None, "gold_recall": None}
    found = [g for g in gold if g in set(selected_ids)]
    return {"gold_found": found,
            "chain_complete": len(found) == len(gold),
            "gold_recall": len(found) / len(gold)}


def audit_question(q, k=None, link_weight=DEFAULT_LINK_WEIGHT,
                   coverage_weight=DEFAULT_COVERAGE_WEIGHT):
    """Audit one normalised question. k precedence: argument > question > 5."""
    k_req = k or q["k"] or DEFAULT_K
    cands = q["candidates"]
    k_eff = min(k_req, len(cands))            # k larger than the pool: take all
    base_ids = baseline_select(cands, k_eff)
    sel_ids, trace = set_select(q["question"], cands, k_eff, link_weight, coverage_weight)

    gold = q["gold"]
    pool = {c["id"] for c in cands}
    base = dict(_chain_stats(base_ids, gold), ids=base_ids)
    sel = dict(_chain_stats(sel_ids, gold), ids=sel_ids, trace=trace)
    rescued = [g for g in gold if g in sel_ids and g not in base_ids]
    lost = [g for g in gold if g in base_ids and g not in sel_ids]
    return {
        "id": q["id"], "question": q["question"], "k": k_eff, "k_requested": k_req,
        "n_candidates": len(cands), "gold_ids": gold, "labelled": bool(gold),
        "gold_not_in_candidates": [g for g in gold if g not in pool],
        "baseline": base, "set_selection": sel,
        "rescued": rescued, "lost": lost, "warnings": list(q["warnings"]),
    }


def _mean(values):
    return sum(values) / len(values) if values else None


def aggregate(results):
    """Aggregate over labelled questions only (no gold -> nothing to score)."""
    lab = [r for r in results if r["labelled"]]
    agg = {"questions": len(results), "labelled": len(lab),
           "unlabelled": len(results) - len(lab)}
    if not lab:
        return agg
    b_rate = _mean([1.0 if r["baseline"]["chain_complete"] else 0.0 for r in lab])
    s_rate = _mean([1.0 if r["set_selection"]["chain_complete"] else 0.0 for r in lab])
    b_rec = _mean([r["baseline"]["gold_recall"] for r in lab])
    s_rec = _mean([r["set_selection"]["gold_recall"] for r in lab])
    agg.update({
        "baseline_chain_completion": b_rate,
        "set_chain_completion": s_rate,
        "chain_completion_delta_points": (s_rate - b_rate) * 100,
        "baseline_mean_gold_recall": b_rec,
        "set_mean_gold_recall": s_rec,
        "gold_recall_delta_points": (s_rec - b_rec) * 100,
        "questions_with_rescue": sum(1 for r in lab if r["rescued"]),
        "questions_with_loss": sum(1 for r in lab if r["lost"]),
        "rescued_gold_total": sum(len(r["rescued"]) for r in lab),
        "lost_gold_total": sum(len(r["lost"]) for r in lab),
    })
    return agg


def audit(questions, file_k=None, k=None, link_weight=DEFAULT_LINK_WEIGHT,
          coverage_weight=DEFAULT_COVERAGE_WEIGHT):
    """Run the audit over normalised questions. k > question k > file k > 5."""
    if link_weight < 0 or coverage_weight < 0:
        raise InputError("weights must be >= 0")
    results = []
    for q in questions:
        kk = k or q["k"] or file_k
        results.append(audit_question(q, kk, link_weight, coverage_weight))
    return {"config": {"k": k, "file_k": file_k, "link_weight": link_weight,
                       "coverage_weight": coverage_weight},
            "aggregate": aggregate(results), "questions": results}


def audit_file(path, **kw):
    file_k, questions = load_questions(path)
    return audit(questions, file_k=file_k, **kw)


# --------------------------------------------------------------------------
# Text report
# --------------------------------------------------------------------------

def _frac(stats, n_gold):
    if stats["chain_complete"] is None:
        return "n/a"
    return f"{len(stats['gold_found'])}/{n_gold} " + ("YES" if stats["chain_complete"] else "no")


def format_report(report):
    cfg = report["config"]
    rows = [("question", "k", "baseline", "set", "rescued", "lost")]
    for r in report["questions"]:
        n = len(r["gold_ids"])
        rows.append((r["id"], str(r["k"]), _frac(r["baseline"], n),
                     _frac(r["set_selection"], n),
                     ",".join(r["rescued"]) or "-", ",".join(r["lost"]) or "-"))
    widths = [max(len(row[i]) for row in rows) for i in range(6)]
    out = [f"rag-chain-audit  link_weight={cfg['link_weight']}  "
           f"coverage_weight={cfg['coverage_weight']}", ""]
    for i, row in enumerate(rows):
        out.append("  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip())
        if i == 0:
            out.append("  ".join("-" * w for w in widths))
    out.append("")
    out.append("selected ids (gold marked *):")
    for r in report["questions"]:
        gold = set(r["gold_ids"])
        mark = lambda ids: " ".join(i + ("*" if i in gold else "") for i in ids)
        out.append(f"  {r['id']}")
        out.append(f"    baseline: {mark(r['baseline']['ids'])}")
        out.append(f"    set     : {mark(r['set_selection']['ids'])}")
        if r["gold_not_in_candidates"]:
            out.append("    note    : gold not in candidate pool (unreachable): "
                       + ", ".join(r["gold_not_in_candidates"]))
        for w in r["warnings"]:
            out.append(f"    warning : {w}")
        if not r["labelled"]:
            out.append("    note    : no gold_ids, excluded from aggregate")
    a = report["aggregate"]
    out.append("")
    if a["labelled"] == 0:
        out.append(f"aggregate: {a['questions']} questions, none with gold_ids; nothing to score")
        return "\n".join(out)
    pct = lambda x: f"{x * 100:.1f}%"
    out.append(f"aggregate over {a['labelled']} labelled question(s)"
               + (f" ({a['unlabelled']} without gold skipped)" if a["unlabelled"] else ""))
    out.append(f"  chain completion : {pct(a['baseline_chain_completion'])} -> "
               f"{pct(a['set_chain_completion'])}  ({a['chain_completion_delta_points']:+.1f} points)")
    out.append(f"  mean gold recall : {pct(a['baseline_mean_gold_recall'])} -> "
               f"{pct(a['set_mean_gold_recall'])}  ({a['gold_recall_delta_points']:+.1f} points)")
    out.append(f"  gold rescued {a['rescued_gold_total']} in {a['questions_with_rescue']} question(s); "
               f"gold lost {a['lost_gold_total']} in {a['questions_with_loss']} question(s)")
    return "\n".join(out)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _positive_int(s):
    v = int(s)
    if v < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return v


def _weight(s):
    v = float(s)
    if v < 0 or not math.isfinite(v):
        raise argparse.ArgumentTypeError("must be a finite number >= 0")
    return v


def build_parser():
    p = argparse.ArgumentParser(prog="rag_chain_audit.py",
                                description="Audit multi-hop RAG retrieval logs for cut bridge passages.")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, helptext in (("audit", "audit a JSON/JSONL retrieval log"),
                           ("demo", "run the bundled sample.json (demo data)")):
        sp = sub.add_parser(name, help=helptext)
        if name == "audit":
            sp.add_argument("input", help="path to .json or .jsonl")
        sp.add_argument("--k", type=_positive_int, default=None,
                        help="passages to keep (overrides file; default 5)")
        sp.add_argument("--json", action="store_true", help="print machine-readable JSON")
        sp.add_argument("--link-weight", type=_weight, default=DEFAULT_LINK_WEIGHT,
                        help=f"bonus for linking to a selected passage (default {DEFAULT_LINK_WEIGHT})")
        sp.add_argument("--coverage-weight", type=_weight, default=DEFAULT_COVERAGE_WEIGHT,
                        help=f"bonus for covering new entities/terms (default {DEFAULT_COVERAGE_WEIGHT})")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    path = args.input if args.cmd == "audit" else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "sample.json")
    try:
        report = audit_file(path, k=args.k, link_weight=args.link_weight,
                            coverage_weight=args.coverage_weight)
    except InputError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        if args.cmd == "demo":
            print("DEMO DATA: invented facts from sample.json, not a benchmark.\n")
        print(format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
