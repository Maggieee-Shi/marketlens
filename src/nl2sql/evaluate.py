"""Evaluate the NL-to-SQL assistant by execution accuracy on 30 hand-labeled questions.

Two scores, both order-insensitive with numbers compared to 2 decimals:
  strict   the predicted result has exactly the gold result's columns and rows
  answer   every gold column appears in the prediction with the same rows; extra
           columns are allowed (e.g. the model also returns the order count it
           filtered on). This is the headline number, since the answer is the same.
A question can list `alt_sql` when it has more than one reasonable reading; matching any
accepted query counts. Label columns are NOT fuzzy-matched (e.g. 'late' vs 1), because a
loose match there could also accept swapped labels; those cases are reviewed by hand.

Usage
  python -m src.nl2sql.evaluate --gold-only     # check every gold query runs (no API key needed)
  python -m src.nl2sql.evaluate                 # full eval, needs ANTHROPIC_API_KEY or OPENAI_API_KEY
  python -m src.nl2sql.evaluate --rescore       # re-score the saved SQL from the last run, no API calls
  python -m src.nl2sql.evaluate --k 8           # ablation: put every table in the prompt
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path

from .assistant import NL2SQLAssistant, SchemaRetriever, run_sql
from .schema_docs import SCHEMA_DOCS

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs"


def _cell(v):
    return round(float(v), 2) if isinstance(v, (int, float)) and not isinstance(v, bool) else v


def normalize(rows: list[tuple]) -> list[tuple]:
    return sorted((tuple(_cell(v) for v in r) for r in rows), key=repr)


def strict_match(gold: list[tuple], pred: list[tuple]) -> bool:
    return normalize(pred) == normalize(gold)


def answer_match(gold: list[tuple], pred: list[tuple]) -> bool:
    """True if some subset of the predicted columns reproduces the gold result exactly."""
    g, p = normalize(gold), normalize(pred)
    if len(g) != len(p):
        return False
    if not g:
        return True
    if len(p[0]) < len(g[0]):
        return False
    gcols = [sorted(map(repr, col)) for col in zip(*g)]
    pcols = [sorted(map(repr, col)) for col in zip(*p)]
    candidates = [[j for j, pc in enumerate(pcols) if pc == gc] for gc in gcols]
    target = sorted(map(repr, g))
    for combo in itertools.product(*candidates):
        if len(set(combo)) == len(combo) and sorted(repr(tuple(r[j] for j in combo)) for r in p) == target:
            return True
    return False


def preview(rows: list[tuple], n: int = 3) -> str:
    return repr(rows[:n]) + (f" ... ({len(rows)} rows)" if len(rows) > n else "")


def score(cases: list[dict], predictions: dict[int, dict]) -> tuple[dict, list[dict]]:
    by_diff = defaultdict(lambda: [0, 0])
    records = []
    for c in cases:
        pred = predictions[c["id"]]
        golds = [run_sql(q) for q in [c["sql"], *c.get("alt_sql", [])]]  # alt_sql: accepted readings
        gold_rows = golds[0]
        pred_rows, error = [], pred.get("error")
        if error is None:
            try:
                pred_rows = run_sql(pred["sql"])
            except Exception as e:
                error = str(e)
        strict = error is None and any(strict_match(g, pred_rows) for g in golds)
        answer = error is None and any(answer_match(g, pred_rows) for g in golds)
        by_diff[c["difficulty"]][0] += answer
        by_diff[c["difficulty"]][1] += 1
        records.append({**pred, "id": c["id"], "question": c["question"], "error": error,
                        "correct": answer, "strict_correct": strict,
                        "gold_sql": c["sql"], "gold_preview": preview(gold_rows),
                        "pred_preview": preview(pred_rows)})
        tag = "PASS" if answer else "FAIL"
        print(f"[{tag}] {c['id']:>2} {c['question'][:70]}")
        if not answer:
            print(f"        gold: {preview(gold_rows)}\n        pred: {error or preview(pred_rows)}")

    n = len(records)
    summary = {
        "execution_accuracy": round(sum(r["correct"] for r in records) / n, 3),
        "strict_accuracy": round(sum(r["strict_correct"] for r in records) / n, 3),
        "by_difficulty": {d: f"{a}/{b}" for d, (a, b) in by_diff.items()},
        "valid_sql_rate": round(sum(r["error"] is None for r in records) / n, 3),
        "fixed_by_self_correction": sum(bool(r.get("retried")) and r["error"] is None for r in records),
        "avg_latency_s": round(sum(r.get("latency_s", 0) for r in records) / n, 2),
    }
    return summary, records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold-only", action="store_true")
    ap.add_argument("--rescore", action="store_true", help="re-score saved predictions, no API calls")
    ap.add_argument("--k", type=int, default=4, help="tables retrieved into the prompt")
    args = ap.parse_args()
    cases = json.loads((HERE / "eval_set.json").read_text())
    out_path = OUT / f"nl2sql_eval_k{args.k}.json"

    # retrieval recall: did the retriever surface every table the gold query uses?
    retriever = SchemaRetriever(k=args.k)
    hits = sum({t for t in SCHEMA_DOCS if re.search(rf"\b{t}\b", c["sql"])}
               <= set(retriever.retrieve(c["question"])) for c in cases)
    print(f"schema retrieval recall@{args.k}: {hits}/{len(cases)}")

    if args.gold_only:
        for c in cases:
            assert run_sql(c["sql"]), f"gold query {c['id']} returned no rows"
        print(f"all {len(cases)} gold queries ran and returned rows")
        return

    if args.rescore:
        saved = json.loads(out_path.read_text())
        model = saved["summary"]["model"]
        predictions = {r["id"]: r for r in saved["cases"]}
    else:
        bot = NL2SQLAssistant(k=args.k)
        model = bot.llm.model
        predictions = {}
        for c in cases:
            a = bot.ask(c["question"])
            predictions[c["id"]] = {"sql": a.sql, "error": a.error, "retried": a.retried,
                                    "tables": a.tables, "latency_s": a.latency_s}

    summary, records = score(cases, predictions)
    summary = {"model": model, "k_tables": args.k,
               "schema_retrieval_recall": f"{hits}/{len(cases)}", **summary}
    OUT.mkdir(exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "cases": records}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
