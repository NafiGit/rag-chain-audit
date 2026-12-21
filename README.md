# rag-chain-audit

Audit your multi-hop RAG retrieval logs for one specific failure: the passage that completes the evidence chain is cut by top-k, and test a set-based selector on the same logs before touching production.

## The problem

Multi-hop questions need a chain of passages. "Which river runs through the birthplace of the architect who designed the Halvard Tower?" needs three:

1. the Tower was designed by *Ione Marsk*,
2. Ione Marsk was born in *Teller Bay*,
3. Teller Bay is on the *Orrin River*.

The question names only the Tower. Passages 2 and 3 never mention it, so a retriever that scores each passage against the question alone ranks them low, below several more passages about the Tower itself. Top-k keeps the Tower trivia and cuts the bridge. The generator then sees an incomplete chain and either guesses or refuses, and nothing in your logs says why.

The idea behind [KNIT (arXiv 2612.30020)](https://arxiv.org/abs/2612.30020) is to choose the top-k *as a set* using entity links between passages, instead of ranking passages one by one. This repo does not implement KNIT; it gives you a small, inspectable version of that idea so you can measure how often your own logs have the problem and whether a link-aware selector would help.

## How the selection works

For each question, `k` passages are chosen greedily. At every step, each remaining candidate gets

    gain = relevance + link_weight * link + coverage_weight * coverage

and the highest gain is taken (ties: higher score, then smaller id, so runs are deterministic).

| term | definition |
|---|---|
| `relevance` | the retriever score, min-max scaled to 0..1 within that question's candidates. It is monotone in score, so with both weights at 0 the result is exactly plain top-k. |
| `link` | 1 if the candidate shares at least one entity with an already selected passage **and that entity is not named in the question**, else 0. Entities the question names are excluded because every on-topic passage shares them; they do not indicate a chain. |
| `coverage` | the fraction of the candidate's items not yet covered by the selected set. Items are its entities plus the question terms (stopwords removed) its text contains. Redundant passages score 0. |

Defaults: `--link-weight 0.7 --coverage-weight 0.3`. They are untuned starting points, not recommendations; sweep them on your own labelled logs.

Per question the audit reports baseline top-k ids, `chain_complete` (all gold ids selected), `gold_recall_at_k`, the same for set selection, and the **rescued** gold ids (selected by the set selector, cut by baseline) and **lost** gold ids (the reverse). In aggregate: chain completion rate, mean gold recall, and the delta in percentage points. Questions with no `gold_ids` are shown but excluded from the aggregate.

## Install and run

No install. Python 3 standard library only (tested on 3.12).

```
python3 rag_chain_audit.py demo
python3 rag_chain_audit.py audit logs.json [--k 5] [--json] [--link-weight X] [--coverage-weight Y]
```

`k` precedence: `--k` flag, then the question's own `"k"`, then the file's top-level `"k"`, then 5. If `k` exceeds a question's candidate count, all candidates are taken. Malformed input prints `error: ...` to stderr and exits with code 2.

### Real output

`python3 rag_chain_audit.py demo` (bundled `sample.json`, **invented demo data**):

```
DEMO DATA: invented facts from sample.json, not a benchmark.

rag-chain-audit  link_weight=0.7  coverage_weight=0.3

question           k  baseline  set      rescued               lost
-----------------  -  --------  -------  --------------------  ----
tower_river        3  1/3 no    3/3 YES  tw_architect,tw_town  -
sensor_country     3  1/3 no    3/3 YES  pl_parent,pl_hq       -
marathon_language  3  1/4 no    2/4 no   km_country            -
kettle_founder     3  2/2 YES   2/2 YES  -                     -
suite_instrument   3  1/2 no    1/2 no   -                     -

selected ids (gold marked *):
  tower_river
    baseline: tw_design* tw_height tw_visit
    set     : tw_design* tw_architect* tw_town*
  sensor_country
    baseline: pl_maker* pl_review pl_sheet
    set     : pl_maker* pl_parent* pl_hq*
  marathon_language
    baseline: km_host* km_route km_record
    set     : km_host* km_country* km_route
  kettle_founder
    baseline: ok_maker* ok_founder* ok_review
    set     : ok_maker* ok_founder* ok_review
  suite_instrument
    baseline: ls_composer* ls_premiere ls_recording
    set     : ls_composer* ls_premiere ls_recording

aggregate over 5 labelled question(s)
  chain completion : 20.0% -> 60.0%  (+40.0 points)
  mean gold recall : 48.3% -> 80.0%  (+31.7 points)
  gold rescued 5 in 3 question(s); gold lost 0 in 0 question(s)
```

Read the table this way: `tower_river` and `sensor_country` are the textbook case, where the whole chain is rescued. `marathon_language` is a four-hop chain with `k=3`, so it improves but cannot finish. `kettle_founder` was already fine. `suite_instrument` shows a case the selector cannot help: the bridge passage says "He spent his whole career as a cellist..." and has no entity annotation, so there is nothing to link through. The headline numbers come from five hand-built questions and say nothing about real retrievers.

With `--link-weight 0 --coverage-weight 0` the same file gives `20.0% -> 20.0%` and zero rescues, as expected.

## Input format

A JSON object (or a bare list of question objects, or JSONL with one question object per line):

```json
{
  "k": 5,
  "questions": [
    {
      "id": "q1",
      "question": "Which river runs through the birthplace of the architect who designed the Halvard Tower?",
      "gold_ids": ["p1", "p7", "p9"],
      "candidates": [
        {"id": "p1", "text": "The Halvard Tower was designed by ...", "score": 0.92,
         "entities": ["Halvard Tower", "Ione Marsk"]}
      ]
    }
  ]
}
```

- `candidates` (required, non-empty): your retriever's output for that question. `id` and a finite numeric `score` are required; `text` and `entities` default to empty. `entities` is a list of strings you computed (NER, KG links, metadata). Matching is case- and whitespace-insensitive.
- `gold_ids`: optional. Missing or empty means unlabelled: no chain metrics for that question, and it is left out of the aggregate. Gold ids that are not among the candidates count against recall (they cannot be retrieved) and are listed as unreachable.
- `id` (question): optional, defaults to `q<position>`; must be unique.
- Duplicate candidate ids inside one question are merged (highest score kept, entities unioned) with a warning in the output.
- Question-level `"k"` is optional.

## HTML explorer

Open `index.html` directly (`file://` works; no server, no network, no CDN). Edit or paste JSON, move the `k`, link and coverage sliders, and the page re-runs. Baseline and set-selected passages sit side by side with chain-complete badges, rescued passages highlighted in gold, bridge entities marked, and aggregate stats on top. It is preloaded with the sample, labelled as demo data. The page contains a JavaScript port of the selector; a test checks that its embedded sample equals `sample.json`, and I checked on the sample that it selects the same ids as the Python at three weight settings.

## Limits

- **Entity extraction is your input.** The tool does not detect entities, resolve aliases ("Marsk" vs "Ione Marsk") or build a graph. Missing or inconsistent entity lists mean missing links, as the `suite_instrument` example shows.
- **Not KNIT.** This is a greedy heuristic inspired by the set-selection idea. There is no learned component and no LLM filter stage, and nothing here reproduces the paper's results.
- Relevance is min-max scaled per question, so a very low-scored but correct passage at the bottom of a small candidate pool gets relevance 0 and relies entirely on link and coverage bonuses.
- Only passages already in your candidate list can be rescued; if the retriever never fetched the bridge, this tool cannot invent it (it reports those gold ids as unreachable).
- `link` is binary and the weights are untuned. Rescues are measured against *your* gold labels; a rescue on a log is evidence about that log only.

## Tests

```
python3 -m unittest -v
```

## Screenshots

![Explorer with graph-linked set selection rescuing bridge passages on demo data](screenshots/explorer-set-selection.png)

*Set selection on the bundled demo data: chain completion rises from 20.0% to 60.0%, and rescued gold passages are highlighted with the bridge entity that linked them in.*

![Explorer with link and coverage weights at zero, reproducing plain top-k on demo data](screenshots/explorer-weights-zero.png)

*The same demo data with link and coverage weights at zero. Set selection collapses to plain top-k and the chains stay broken, which is the control state.*


## License

MIT, see `LICENSE`.
