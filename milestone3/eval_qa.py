"""Question-answering test set (section 6): which stage fails? Gold facts = rows returned by the
correct template at evaluation time (never hand-written numbers).

Usage: python eval_qa.py [--tag first]"""
import argparse
import json

import pandas as pd

from config import APP_DIR
from graph import KnowledgeGraph
from pipeline import Assistant, new_session
from templates import parameters

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="first")
tag = ap.parse_args().tag

graph = KnowledgeGraph()
assistant = Assistant(graph=graph)
items = json.loads((APP_DIR / "data" / "qa_testset.json").read_text(encoding="utf-8"))

records = []
for item in items:
    session = new_session()
    for message in item["turns"]:
        turn = assistant.handle(message, session)
    stage = ""
    gold_rows = None
    if "gold" in item:
        entities, _ = assistant.gazetteer.extract(item["gold"])
        gold_rows, _, _ = graph.run(item["template"], parameters(entities))
    if item.get("intent") and turn.get("intent") != item["intent"]:
        stage = "intent"
    elif turn["kind"] != item["kind"]:
        stage = {"refusal": "intent", "rephrase": "intent", "clarify": "entity", "no_data": "entity"}.get(turn["kind"], "intent")
        if item["kind"] == "clarify":
            stage = "entity"
    elif item.get("template") and turn.get("template") != item["template"]:
        stage = "query"
    elif gold_rows is not None and turn.get("rows") != gold_rows:
        stage = "entity"
    records.append({"type": item["type"], "question": " | ".join(item["turns"]), "expected": item["kind"],
                    "got": turn["kind"], "intent": turn.get("intent"), "template": turn.get("template"),
                    "passed": stage == "", "failed_stage": stage,
                    "gold_first_row": json.dumps(gold_rows[0], ensure_ascii=False) if gold_rows else ""})

table = pd.DataFrame(records)
table.to_csv(APP_DIR / "results" / f"qa_results_{tag}.csv", index=False, encoding="utf-8-sig")
print(f"{table.passed.sum()}/{len(table)} passed")
print(table.groupby("type").passed.agg(["sum", "count"]).to_string())
print("\nfailures by stage:", table[~table.passed].failed_stage.value_counts().to_dict())
for r in table[~table.passed].itertuples():
    print(f"  [{r.failed_stage}] {r.question} -> {r.got} / {r.intent} / {r.template} (expected {r.expected})")
