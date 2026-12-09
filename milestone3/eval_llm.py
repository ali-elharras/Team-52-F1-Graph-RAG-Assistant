"""LLM comparison (sections 3 and 6): same prompts and same retrieved rows for every model,
zero-shot vs few-shot, automatic metrics, qualitative sheet and error analysis.

Usage:  python eval_llm.py --tag first            (first run)
        python eval_llm.py --tag improved --prompt improved --only-explanations   (before and after)
        python eval_llm.py --tag final --prompt improved            (current system, sheet for the raters)
Answers are cached in results/llm_<tag>.jsonl, so an interrupted run continues where it stopped."""
import argparse
import json
import re
import time

import pandas as pd

import llm
from config import APP_DIR
from entities import Gazetteer, normalise
from graph import KnowledgeGraph
from prediction import Predictor
from templates import TEMPLATES, parameters

OUT = APP_DIR / "results"
STYLES = ["zero_shot", "few_shot"]
REFUSAL_WORDS = re.compile(r"\b(cannot|can t|can not|don t|do not|not (enough|available|include|contain|provide)|"
                           r"no (data|information)|insufficient|unable|sorry|outside)\b")
FEATURE_WORDS = {
    "grid_pos": ["grid position", "grid slot", "starting position", "start", "grid"],
    "q1_gap_pct": ["q1", "qualifying gap", "gap to"], "grid_penalty": ["penalty"], "has_quali": ["qualifying record"],
    "drv_podium_rate_last5": ["podium rate", "recent podium", "last 5", "last five"],
    "drv_avg_finish_last5": ["average finish"], "drv_races_before": ["experience", "races before", "career race"],
    "drv_career_podium_rate": ["career podium"], "con_podium_rate_last5": ["team podium", "team s podium", "team s recent podium"],
    "con_best_finish_last5": ["best finish"], "con_mech_dnf_rate_last10": ["mechanical", "reliability", "failure"],
    "drv_champ_pos_before": ["championship position", "championship standing", "driver championship"],
    "drv_season_wins_before": ["wins this season", "season wins", "wins so far"],
    "con_champ_pos_before": ["team championship", "constructor championship", "team s championship"],
    "field_size": ["field", "number of cars", "cars in the race"],
}
CAUSAL = re.compile(r"\b(caus\w+|because of|leads? to|led to|results? in|resulted in|thanks to|due to|made him|will win)\b")


def numbers(text):
    return {round(float(x), 3) for x in re.findall(r"(?<![A-Za-z\d])\d+(?:\.\d+)?", str(text).replace(",", ""))}


def allowed_numbers(*texts):
    base = set()
    for text in texts:
        base |= numbers(text)
    extra = set()
    for n in base:
        extra |= {round(n * 100, 3), round(n * 100, 1), float(round(n * 100)), round(n, 1), round(n, 2), float(round(n))}
    return base | extra | {1.0, 2.0, 3.0}  # podium places / list numbering


def correctness(answer, rows, fields, count):
    """Share of the facts the question asks for (data/llm_questions.json says which columns and how many rows
    of the template result) that appear in the answer. The values themselves always come from the graph."""
    said, text = numbers(answer), normalise(answer)
    wanted = [row[f] for row in rows[:count] for f in fields if row.get(f) is not None]
    hit = 0
    for value in wanted:
        if isinstance(value, str) and re.fullmatch(r"\d+(\.\d+)?", value):
            value = float(value)
        if isinstance(value, (int, float)):
            hit += any(abs(s - value) < 0.006 or abs(s - value * 100) < 0.6 for s in said) or (value == 0 and "no " in answer.lower())
        else:
            parts = normalise(value).split()
            hit += bool(parts) and (normalise(value) in text or parts[-1] in text.split())
    return hit / len(wanted)


class Judge:
    def __init__(self, gazetteer):
        self.surnames = {normalise(n).split()[-1] for n in gazetteer.driver_name.values()}
        self.teams = {normalise(n) for n in gazetteer.constructor_name.values()}
        self.common = {"may", "best", "day", "long", "love", "team", "race", "win", "first", "april", "march", "page"}

    def extras(self, answer, context_text):
        """Numbers, drivers or teams in the answer that are not in the context."""
        body = re.sub(r"(?m)^\s*\d+[.)]\s", "", answer)
        extra = [str(n) for n in numbers(body) - allowed_numbers(context_text)]
        context = " " + normalise(context_text) + " "
        for word in set(re.findall(r"\b[A-ZÀ-Þ][\wà-ÿ'-]+", body)):
            token = normalise(word)
            if token in self.surnames and token not in self.common and f" {token} " not in context:
                extra.append(word)
        text = " " + normalise(body) + " "
        for team in self.teams:
            if len(team) > 4 and team not in self.common and f" {team} " in text and f" {team} " not in context:
                extra.append(team)
        return extra


def cached_call(cache, path, key, model, messages):
    if key not in cache:
        result = llm.call(model, messages, retries=8)
        if not result["ok"]:
            print("   FAILED", model, result["error"][:150])
            return result  # not cached, so a later run tries again
        cache[key] = result
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"key": key, **result}, ensure_ascii=False) + "\n")
        time.sleep(1)
    return cache[key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="first")
    ap.add_argument("--prompt", default="base", choices=["base", "improved"])
    ap.add_argument("--only-explanations", action="store_true")
    args = ap.parse_args()
    graph = KnowledgeGraph()
    gaz = Gazetteer()
    predictor = Predictor(gaz)
    judge = Judge(gaz)
    path = OUT / f"llm_{args.tag}.jsonl"
    cache = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            cache[record["key"]] = record

    items = json.loads((APP_DIR / "data" / "llm_questions.json").read_text(encoding="utf-8"))
    records = []
    for number, item in enumerate(items, 1):
        kind, question = item["intent"], item["question"]
        if args.only_explanations and kind != "podium_prediction":
            continue
        print(f"[{number}/{len(items)}] {question}", flush=True)
        if kind == "podium_prediction":
            entities, _ = gaz.extract(question)
            values, _, context = predictor.prefill(entities, question)
            result = predictor.predict(values)
            facts = predictor.graph_facts(graph, context)
            messages = {"zero_shot": predictor.explanation_messages(values, result, context, facts, version=args.prompt)}
        elif kind == "out_of_scope":
            messages = {s: llm.answer_messages(question, "unknown", {}, [], "Grand Prix data 1950-2024 only.",
                                               few_shot=s == "few_shot") for s in STYLES}
        else:
            entities, _ = gaz.extract(question)
            rows, _, _ = graph.run(item["template"], parameters(entities))
            scope = TEMPLATES[item["template"]]["scope"]
            if not rows:
                print("   no rows for gold template, skipped")
                continue
            messages = {s: llm.answer_messages(question, kind, gaz.describe(entities), rows, scope,
                                               few_shot=s == "few_shot") for s in STYLES}
        for style, prompt in messages.items():
            context_text = prompt[-1]["content"].split("\n\nTask")[0]
            for model in llm.MODELS:
                reply = cached_call(cache, path, f"{number}|{style}|{model}", model, prompt)
                if not reply["ok"]:
                    continue
                answer = reply["answer"]
                record = {"item": number, "intent": kind, "question": question, "style": style, "model": model,
                          "answer": answer, "latency": reply["latency"], "input_tokens": reply["input_tokens"],
                          "output_tokens": reply["output_tokens"], "causal_language": bool(CAUSAL.search(answer.lower()))}
                if kind == "out_of_scope":
                    record["refused"] = bool(REFUSAL_WORDS.search(normalise(answer)))
                elif kind == "podium_prediction":
                    top = [c["feature"] for c in (result["up"][:2] + result["down"][:1])]
                    text = normalise(answer)
                    named = [f for f in top if any(w in text for w in FEATURE_WORDS[f])]
                    record["explanation_fidelity"] = len(named) / len(top)
                    record["extras"] = "; ".join(judge.extras(answer, context_text))
                    record["faithful"] = not record["extras"]
                else:
                    record["correctness"] = correctness(answer, rows, item["check_fields"], item["check_rows"])
                    record["extras"] = "; ".join(judge.extras(answer, context_text))
                    record["faithful"] = not record["extras"]
                records.append(record)

    table = pd.DataFrame(records)
    table.to_csv(OUT / f"llm_answers_{args.tag}.csv", index=False)
    for column in ("refused", "faithful", "correctness", "explanation_fidelity"):
        if column not in table:
            table[column] = None
    for column in ("refused", "faithful"):
        table[column] = table[column].astype("boolean").astype("Float64")
    summary = table.groupby(["model", "style"]).agg(
        answers=("answer", "size"), correctness=("correctness", "mean"), faithfulness=("faithful", "mean"),
        out_of_scope_refusal=("refused", "mean"), explanation_fidelity=("explanation_fidelity", "mean"),
        causal_language=("causal_language", "mean"), mean_latency_s=("latency", "mean"),
        mean_input_tokens=("input_tokens", "mean"), mean_output_tokens=("output_tokens", "mean"))
    summary.round(3).to_csv(OUT / f"llm_summary_{args.tag}.csv")
    print(summary.round(3).to_string())

    if args.only_explanations:
        return
    # qualitative sheet: every model's answer to the 4 questions per intent (zero-shot is the only style for predictions)
    chosen = table[(table["style"] == "few_shot") | (table.intent == "podium_prediction")]
    first_four = table.drop_duplicates("item").groupby("intent").head(4)["item"]  # 4 questions per intent = 40
    chosen = chosen[chosen["item"].isin(first_four)]
    sheet = chosen[["item", "intent", "question", "model", "answer", "causal_language"]].rename(
        columns={"causal_language": "causal_flag_auto"})
    for column in ("rater1_fluency_1to5", "rater2_fluency_1to5", "rater_causal_flag_yes_no"):
        sheet[column] = ""
    target = OUT / f"qualitative_sheet_{args.tag}.csv"
    if target.is_file() and pd.read_csv(target, encoding="utf-8-sig").rater1_fluency_1to5.notna().any():
        print(f"{target.name} already has ratings, so it was left unchanged")
        return
    sheet.to_csv(target, index=False, encoding="utf-8-sig")
    print(f"qualitative sheet: {len(sheet)} answers -> {target.name}")


if __name__ == "__main__":
    main()
