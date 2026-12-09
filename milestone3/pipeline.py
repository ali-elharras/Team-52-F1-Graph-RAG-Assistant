"""Connects the stages: intent -> entities -> session cache -> template -> graph -> (answer by the LLM)."""
import json
import re
import time

import llm
from config import LOG_DIR
from entities import Gazetteer, normalise
from intents import NOT_IN_GRAPH, EmbeddingClassifier, deployed_intent, is_follow_up_form, rule_intent
from templates import TEMPLATES, choose_template, missing_entities, parameters

PRONOUNS = re.compile(r"\b(he|him|his|she|her|they|them|their|that (team|driver|race|circuit|season)|the same|there)\b")

REPHRASE = "I am not sure what you are asking. Could you rephrase the question?"
REFUSAL = ("Sorry, I do not have the knowledge to answer that. I can answer Formula 1 questions about results, "
           "drivers, teams, circuits, qualifying, pit stops and seasons (1950-2024), or predict a podium.")
NO_DATA = "The knowledge graph has no data for that question."


def new_session():
    return {"cache": {"intent": None, "template": None, "entities": {}}, "pending": None}


def merge(cached, new):
    """A follow-up reuses the cache and replaces only the slots the new message names."""
    out = dict(cached)
    if any(k in new for k in ("year", "year_from", "year_to")):
        for k in ("year", "year_from", "year_to"):
            out.pop(k, None)
    if "grand_prix" in new or "circuit" in new:
        out.pop("grand_prix", None)
        out.pop("circuit", None)
    if "drivers" in new and len(new["drivers"]) == 1 and len(cached.get("drivers", [])) == 2:
        new = {**new, "drivers": [cached["drivers"][0], new["drivers"][0]]}
    out.update(new)
    return out


def follow_up_template(cached, intent, message, named, entities):
    """Keep the last query, unless the follow-up asks for something else: it has a keyword that picks
    another template, or it names a place the last query cannot filter on."""
    asked = choose_template(intent, message, entities)
    if asked != choose_template(intent, "", entities):
        return asked
    if ({"circuit", "grand_prix"} & set(named)) and not re.search(r"\$(circuitId|grand_prix)\b", TEMPLATES[cached]["cypher"]):
        return asked
    return cached


class Assistant:
    def __init__(self, graph=None):
        self.gazetteer = Gazetteer()
        self.graph = graph
        self.embedding = EmbeddingClassifier(self.gazetteer)

    def classify(self, message, entities, cached=None):
        # "How many points did he score?" is classified with the remembered name in place of "he"
        cached = cached or {}
        for key, names, pattern in (("drivers", self.gazetteer.driver_name, r"\b(he|him|his|she|her)\b"),
                                    ("constructors", self.gazetteer.constructor_name, r"\b(they|them|their|that team)\b")):
            if cached.get(key) and not entities.get(key) and re.search(pattern, message, flags=re.I):
                message = re.sub(pattern, names[cached[key][0]], message, flags=re.I)
                entities = {**entities, key: cached[key][:1]}
        return deployed_intent(self.embedding, message, entities)

    # ------------------------------------------------------------------
    def handle(self, message, session):
        """Process one user message. Returns a dict; `kind` is answer, clarify, rephrase,
        refusal, no_data, prediction or error."""
        pending, session["pending"] = session.get("pending"), None
        entities, ambiguous = self.gazetteer.extract(message)

        # 1. reply to "which Schumacher did you mean?"
        if pending and pending["type"] == "ambiguous":
            text = normalise(message)
            chosen = [i for i, name in pending["item"]["options"].items()
                      if text and (text in normalise(name).split() or text == normalise(name)
                                   or normalise(name) in text)]
            if len(chosen) != 1:
                first = [i for i, name in pending["item"]["options"].items() if normalise(name).split()[0] in text.split()]
                chosen = first if len(first) == 1 else chosen
            if len(chosen) == 1:
                kind = pending["item"]["type"]
                resolved = dict(pending["entities"])
                if kind == "circuit":
                    resolved["circuit"] = chosen[0]
                else:
                    key = "drivers" if kind == "driver" else "constructors"
                    resolved[key] = resolved.get(key, []) + [chosen[0]]
                return self._route(pending["message"], session, resolved, pending["ambiguous"][1:],
                                   forced=pending.get("intent"))

        # 2. reply to "which season do you mean?"
        if pending and pending["type"] == "missing" and entities and rule_intent(message, entities) is None:
            combined = merge(pending["entities"], entities)
            if len(entities.get("drivers", [])) == 1 and len(pending["entities"].get("drivers", [])) == 1:
                combined["drivers"] = pending["entities"]["drivers"] + entities["drivers"]
            return self._route(pending["message"], session, combined, ambiguous,
                               forced=pending["intent"], forced_template=pending["template"])

        return self._route(message, session, entities, ambiguous)

    def _route(self, message, session, entities, ambiguous, forced=None, forced_template=None):
        cache = session["cache"]
        out = {"message": message, "intent": None, "template": None, "entities": {}}

        # intent, with follow-up handling
        named_intent = rule_intent(message, entities)
        if cache["intent"] == "head_to_head" and named_intent == "qualifying_grid":
            named_intent = None  # "And in qualifying?" is still a comparison of the same two drivers
        follow_up = bool(cache["intent"]) and is_follow_up_form(message, entities or ambiguous) \
            and named_intent is None and not NOT_IN_GRAPH.search(normalise(message))
        if forced:
            intent = forced
        elif follow_up:
            intent = cache["intent"]
        else:
            intent = self.classify(message, entities, cache["entities"])
        out["intent"] = intent
        if intent is None:
            return {**out, "kind": "rephrase", "text": REPHRASE}
        if intent == "out_of_scope":
            return {**out, "kind": "refusal", "text": REFUSAL}  # the cache is left untouched

        if ambiguous:
            item = ambiguous[0]
            session["pending"] = {"type": "ambiguous", "item": item, "message": message, "entities": entities,
                                  "ambiguous": ambiguous, "intent": intent}
            names = ", ".join(item["options"].values())
            return {**out, "kind": "clarify", "text": f"Which {item['type']} do you mean by '{item['text']}': {names}?"}

        # session cache
        text, named = normalise(message), entities
        if cache["intent"] and (follow_up or is_follow_up_form(message, entities)):
            entities = merge(cache["entities"], entities)
        elif PRONOUNS.search(text):
            carried = {k: v for k, v in cache["entities"].items()
                       if k in ("drivers", "constructors") or re.search(r"\b(that|same|there)\b", text)}
            entities = merge(carried, entities)
        out["entities"] = entities

        if intent == "podium_prediction":
            if not entities.get("drivers"):
                session["pending"] = {"type": "missing", "message": message, "entities": entities,
                                      "intent": intent, "template": None}
                return {**out, "kind": "clarify", "text": "Which driver should I predict for?"}
            session["cache"] = {"intent": intent, "template": None, "entities": entities}
            return {**out, "kind": "prediction", "text": "Opening the prediction view with these details."}

        template = forced_template
        if template is None:
            if follow_up and cache["template"] and TEMPLATES[cache["template"]]["intent"] == intent:
                template = follow_up_template(cache["template"], intent, message, named, entities)
            else:
                template = choose_template(intent, message, entities)
        out["template"] = template
        question = missing_entities(template, entities)
        if question:
            session["pending"] = {"type": "missing", "message": message, "entities": entities,
                                  "intent": intent, "template": template}
            return {**out, "kind": "clarify", "text": question}
        session["cache"] = {"intent": intent, "template": template, "entities": entities}

        try:
            rows, used, subgraph = self.graph.run(template, parameters(entities))
        except Exception as error:
            return {**out, "kind": "error", "text": "The knowledge graph is not reachable.", "error": str(error)}
        spec = TEMPLATES[template]
        out.update(cypher=spec["cypher"], parameters=used, rows=rows, subgraph=subgraph, scope=spec["scope"])
        if not rows:
            return {**out, "kind": "no_data", "text": NO_DATA}
        return {**out, "kind": "answer", "text": None}

    # ------------------------------------------------------------------
    def answer(self, turn, model_id, few_shot=True):
        """Word the retrieved rows with one model; fall back to a direct reading of the rows."""
        messages = llm.answer_messages(turn["message"], turn["intent"], self.gazetteer.describe(turn["entities"]),
                                       turn["rows"], turn["scope"], few_shot=few_shot)
        result = llm.call(model_id, messages)
        result["prompt"] = messages
        if not result["ok"]:
            result["answer"] = llm.fallback_answer(turn["rows"], turn["scope"])
        return result


def log_turn(turn, answers=(), message=None):
    """One JSON line per turn (and per model). `message` is what the user typed in this turn."""
    LOG_DIR.mkdir(exist_ok=True)
    base = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "user_message": message or turn["message"], "question": turn["message"], "kind": turn["kind"],
            "intent": turn.get("intent"), "entities": turn.get("entities"), "template": turn.get("template"),
            "cypher": turn.get("cypher"), "parameters": turn.get("parameters"), "results": turn.get("rows")}
    records = [{**base, "model": a["model"], "prompt": a.get("prompt"), "answer": a["answer"],
                "latency_seconds": a["latency"], "input_tokens": a["input_tokens"],
                "output_tokens": a["output_tokens"], "error": a["error"]} for a in answers] \
        or [{**base, "model": None, "prompt": None, "answer": turn.get("text"), "latency_seconds": None,
             "input_tokens": None, "output_tokens": None, "error": turn.get("error")}]
    with open(LOG_DIR / "turns.jsonl", "a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
