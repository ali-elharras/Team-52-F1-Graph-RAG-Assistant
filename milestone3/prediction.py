"""Podium prediction explainer (section 4). Loads the saved Milestone 1 model; never fits a model."""
import json
import math
import re

import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from config import ARTIFACTS
from entities import normalise
from features import build_feature_table
from llm import call
from templates import TEMPLATES, parameters

# name: (label, kind, min, max, help text, may be "not available")
# Limits come from the data seen from 2003 on (artifacts/feature_ranges.csv), rounded to natural bounds.
FORM = {
    "grid_pos": ("Grid position (slot)", "int", 1, 24, "Starting slot; use the field size for a pit-lane start. 1-24 since 2003.", False),
    "q1_gap_pct": ("Q1 gap to fastest (%)", "float", 0.0, 45.0, "How much slower than the fastest Q1 lap. 0 = fastest. Highest seen: 44.8%.", True),
    "grid_penalty": ("Grid penalty (places)", "int", -24, 24, "Grid slot minus qualifying position. Positive = moved back. Seen: -8 to 23.", True),
    "has_quali": ("Has a qualifying record", "int", 0, 1, "1 = the driver has a qualifying result, 0 = none.", False),
    "drv_podium_rate_last5": ("Driver podium rate, last 5 races", "float", 0.0, 1.0, "Share from 0 to 1.", True),
    "drv_avg_finish_last5": ("Driver average finish, last 5 races", "float", 1.0, 24.0, "Finishing position, 1-24.", True),
    "drv_races_before": ("Driver races before this one", "int", 0, 450, "Career race count. Highest seen: 401.", False),
    "drv_career_podium_rate": ("Driver career podium rate", "float", 0.0, 1.0, "Share from 0 to 1.", True),
    "con_podium_rate_last5": ("Team podium rate, last 5 races", "float", 0.0, 1.0, "Share of the team's cars, 0 to 1.", True),
    "con_best_finish_last5": ("Team average best finish, last 5 races", "float", 1.0, 24.0, "Position, 1-24.", True),
    "con_mech_dnf_rate_last10": ("Team mechanical failure rate, last 10 races", "float", 0.0, 1.0, "Share from 0 to 1.", True),
    "drv_champ_pos_before": ("Driver championship position before race", "int", 1, 30, "Not available in the first race of a season. 1-30.", True),
    "drv_season_wins_before": ("Driver wins this season before race", "int", 0, 24, "A season has at most 24 races.", False),
    "con_champ_pos_before": ("Team championship position before race", "int", 1, 12, "Not available in the first race of a season. 1-12.", True),
    "field_size": ("Cars in the race", "int", 6, 26, "Number of starters. 6-24 since 2003.", False),
}

ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
            "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "fifteenth": 15, "twentieth": 20}


def features_in_message(message):
    """Pre-race values the user typed, e.g. 'from pole', 'qualified 2nd', '3 wins this season', '20 cars'."""
    text = normalise(message)
    for word, number in ORDINALS.items():
        text = re.sub(rf"\b{word}\b", f"{number}th", text)
    found = {}
    n = r"p?(\d{1,2})(?:st|nd|rd|th)?\b"
    patterns = {  # the order matters: each matched phrase is removed before the next search
        "grid_penalty": rf"\b{n} (?:place|grid)(?: grid)? penalty|\bpenalty of {n}",
        "con_champ_pos_before": rf"\b(?:team|constructor)(?: is| are)? {n} in the",
        "drv_champ_pos_before": rf"\b{n} in the (?:drivers? )?(?:championship|standings)",
        "drv_season_wins_before": rf"\b{n} wins? (?:this season|so far)",
        "field_size": rf"\b{n} (?:cars|starters)\b",
        "quali": rf"\bqualif\w+ (?:in )?(?:position )?{n}",
        "grid_pos": rf"\b(?:starting|starts|start|grid position|grid slot|grid)(?: from| in| at)?(?: position)? {n}"
                    rf"|\bfrom {n} on the grid",
    }
    for name, pattern in patterns.items():
        if match := re.search(pattern, text):
            found[name] = int(next(g for g in match.groups() if g))
            text = text.replace(match[0], " ")
    if re.search(r"\b(from|on) pole\b", text):
        found.setdefault("grid_pos", 1)
    if (quali := found.pop("quali", None)) is not None:  # the grid slot follows qualifying unless stated
        found.setdefault("grid_pos", quali + found.get("grid_penalty", 0))
        found.update(grid_penalty=found["grid_pos"] - quali, has_quali=1)
    return found


def validate(values):
    """Return a list of problems. Empty list = safe to predict. A value of None must be allowed explicitly."""
    problems = []
    for name, (label, kind, low, high, _, optional) in FORM.items():
        if name not in values or (values[name] == "") or (values[name] is None and not optional):
            problems.append(f"{label}: a value is missing.")
            continue
        value = values[name]
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            problems.append(f"{label}: '{value}' is not a number.")
            continue
        if not math.isfinite(number) or not low <= number <= high:
            problems.append(f"{label}: {value} is outside the valid range {low} to {high}.")
        elif kind == "int" and number != int(number):
            problems.append(f"{label}: must be a whole number.")
    if not problems and values["grid_pos"] > values["field_size"]:
        problems.append("Grid position cannot be larger than the number of cars in the race.")
    return problems


def percent_sign(answer, probability):
    """A model sometimes writes "a probability of 7.1 percentage points". Factor sizes are in points, the
    probability itself is a percent, so only that number is corrected."""
    number = re.escape(f"{100 * probability:.1f}")
    pattern = (r"((?:probability|chance)(?:(?!\bby\b|\bup\b|\bdown\b)[^\n]){0,90}?\b(?:of|is|at)\b[^\d\n]{0,15}"
               + number + r"\**)\s*percentage points")
    return re.sub(pattern, r"\1%", answer, flags=re.I)


class Predictor:
    def __init__(self, gazetteer):
        saved = joblib.load(ARTIFACTS / "podium_model.joblib")
        self.model, self.threshold, self.features = saved["model"], saved["threshold"], saved["features"]
        self.medians = saved["train_medians"]
        self.global_findings = json.loads((ARTIFACTS / "global_findings.json").read_text())
        # same explainer setup as Milestone 1
        background = saved["background"]
        self.shap = shap.LinearExplainer(self.model[-1], shap.maskers.Independent(background, max_samples=len(background)))
        self.lime = LimeTabularExplainer(saved["train_imputed"], feature_names=self.features,
                                         class_names=["no podium", "podium"], mode="classification", random_state=42)
        self.table, clean = build_feature_table()  # pre-race features from the CSVs, leakage-safe
        results = clean["results"].sort_values("positionOrder").drop_duplicates(["raceId", "driverId"])
        self.finish = results.set_index(["raceId", "driverId"])["positionOrder"].to_dict()
        self.gazetteer = gazetteer

    # ------------------------------------------------------------------ inputs
    def find_race(self, entities):
        races = self.gazetteer.races
        if not entities.get("year") or not (entities.get("grand_prix") or entities.get("circuit")):
            return None
        match = races[races.year == entities["year"]]
        if entities.get("grand_prix"):
            match = match[match["name"] == entities["grand_prix"]]
        if entities.get("circuit"):
            match = match[match.circuitId == entities["circuit"]]
        return None if match.empty else match.iloc[0]

    def prefill(self, entities, message=""):
        """Form values for a chat request. Returns (values, names supplied by the user, context)."""
        driver = entities["drivers"][0] if entities.get("drivers") else None
        race = self.find_race(entities)
        context = {"driverId": driver, "raceId": None, "date": None, "title": "Hypothetical race",
                   "constructorId": None, "circuitId": entities.get("circuit"),
                   "source": "typical (median) values of the training data"}
        if driver is not None:
            context["driver"] = self.gazetteer.driver_name[driver]
        if race is not None:
            context.update(raceId=int(race.raceId), date=str(race.date)[:10], circuitId=int(race.circuitId),
                           title=f"{race.year} {race['name']}")
        row = None
        if driver is not None:
            own = self.table[self.table.driverId == driver]
            exact = own[own.raceId == context["raceId"]]
            if not exact.empty:
                row = exact.iloc[0]
                context["source"] = f"the real pre-race values for {context['title']}"
            else:
                # leakage rule: for a past event, never use values from after it
                earlier = own[own.date < pd.Timestamp(context["date"])] if context["date"] else own
                if not earlier.empty:
                    row = earlier.iloc[-1]
                    when = "before this event" if context["date"] else "in the data"
                    context["source"] = f"the driver's values from their latest race {when} ({row['date']:%Y-%m-%d})"
            if row is not None:
                context["constructorId"] = int(row.constructorId)
                if not exact.empty:
                    context["actual_finish"] = int(self.finish[(context["raceId"], driver)])
        values = {}
        for name, (_, kind, _, _, _, optional) in FORM.items():
            value = row[name] if row is not None else self.medians[name]
            if pd.isna(value):
                values[name] = None if optional else self.medians[name]
                continue
            values[name] = int(round(float(value))) if kind == "int" else round(float(value), 3)
        supplied = features_in_message(message)
        values.update(supplied)
        return values, sorted(supplied), context

    # ------------------------------------------------------------------ prediction
    def predict(self, values):
        problems = validate(values)
        if problems:
            return {"ok": False, "problems": problems}
        row = pd.DataFrame([values]).reindex(columns=self.features).astype(float)
        probability = float(self.model.predict_proba(row)[0, 1])
        prepared = pd.DataFrame(self.model[:-1].transform(row), columns=self.features)
        explanation = self.shap(prepared)
        explanation.feature_names = self.features
        explanation.data = self.model[0].transform(row)  # show original units, as in Milestone 1
        logit = math.log(probability / (1 - probability))
        contributions = []
        for name, shap_value in zip(self.features, explanation.values[0]):
            without = 1 / (1 + math.exp(-(logit - shap_value)))
            contributions.append({"feature": name, "label": FORM[name][0], "value": values[name],
                                  "shap_log_odds": round(float(shap_value), 3),
                                  "approx_points": round(100 * (probability - without), 1)})
        contributions.sort(key=lambda c: -abs(c["shap_log_odds"]))
        return {"ok": True, "probability": probability, "podium": probability >= self.threshold,
                "threshold": self.threshold, "contributions": contributions,
                "up": [c for c in contributions if c["shap_log_odds"] > 0.05][:4],
                "down": [c for c in contributions if c["shap_log_odds"] < -0.05][:4],
                "shap_explanation": explanation[0]}

    def lime_explanation(self, values):
        row = pd.DataFrame([values]).reindex(columns=self.features).astype(float)
        predict = lambda x: self.model.predict_proba(pd.DataFrame(x, columns=self.features))
        return self.lime.explain_instance(self.model[0].transform(row)[0], predict, num_features=8)

    # ------------------------------------------------------------------ explanation
    @staticmethod
    def graph_facts(graph, context):
        """Supporting facts from the knowledge graph, from races strictly BEFORE the scored race."""
        if graph is None or not context.get("date"):
            return []
        year = int(context["date"][:4])
        wanted = []
        if context.get("driverId") is not None:
            if context.get("circuitId"):
                wanted.append(("driver_circuit_record", {"drivers": [context["driverId"]], "circuit": context["circuitId"]},
                               "Driver's earlier record at this circuit"))
            wanted.append(("driver_summary", {"drivers": [context["driverId"]], "year_from": year - 1, "year_to": year},
                           f"Driver in {year - 1}-{year}, before this race"))
        if context.get("constructorId") is not None:
            wanted.append(("constructor_reliability", {"constructors": [context["constructorId"]], "year_from": year - 1,
                                                       "year_to": year}, f"Team reliability {year - 1}-{year}, before this race"))
        facts = []
        for template, entities, title in wanted:
            try:
                rows, used, _ = graph.run(template, parameters(entities, before=context["date"]))
            except Exception:
                continue
            if rows:
                facts.append({"fact": title, "template": template, "cypher": TEMPLATES[template]["cypher"],
                              "parameters": used, "result": rows[0]})
        return facts

    def explanation_messages(self, values, result, context, facts, version="improved"):
        strip = lambda items: [{"feature": c["label"], "value": c["value"],
                                "change_in_percentage_points": c["approx_points"]} for c in items]
        payload = {
            "race": context.get("title"), "driver": context.get("driver", "not specified"),
            "podium_probability_percent": round(100 * result["probability"], 1),
            "decision": "podium" if result["podium"] else "not podium",
            "decision_threshold_percent": round(100 * result["threshold"], 1),
            "feature_values": {FORM[k][0]: v for k, v in values.items()},
            "pushed_probability_up": strip(result["up"]),
            "pushed_probability_down": strip(result["down"]),
            "features_the_model_relies_on_most_overall": [FORM[f][0] for f in list(self.global_findings["mean_abs_shap"])[:4]],
            "earlier_facts_from_knowledge_graph": [{"fact": f["fact"], **f["result"]} for f in facts],
        }
        task = ("Explain this podium prediction to a Formula 1 fan with no technical background, in under 150 words.\n"
                "- Say which features pushed the probability up, which pushed it down, and by roughly how many percentage points.\n"
                "- These show what the MODEL relies on. Never say a feature causes, caused or leads to a podium.\n"
                "- Use only the context. Do not invent any feature, value or fact. Do not use the words SHAP or log-odds.\n"
                "- If there are knowledge graph facts, mention at most two as background.")
        if version == "improved":  # added after the first run: explanation fidelity was the weakest metric
            lines = [f"{n}. {c['label']} (value {c['value']}) pushed the probability "
                     f"{'UP' if c['shap_log_odds'] > 0 else 'DOWN'} by about {abs(c['approx_points'])} points"
                     for n, c in enumerate(sorted(result["up"][:2] + result["down"][:2],
                                                  key=lambda c: -abs(c["shap_log_odds"])), 1)]
            task += ("\n\nMain factors, biggest first. Mention EVERY one of them, call each by its name, and keep its "
                     "direction and size:\n" + "\n".join(lines) +
                     f"\n\nThe podium probability is exactly {payload['podium_probability_percent']}%. Copy it as written."
                     "\n- Write every number in digits (for example 22.5), followed by the words percentage points."
                     "\n- Do not guess why a factor matters to the model.")
        return [{"role": "system", "content": "You are a Formula 1 pundit who explains a statistical model's "
                                              "estimate in plain, honest language."},
                {"role": "user", "content": "Context:\n" + json.dumps(payload, ensure_ascii=False, default=str)
                                            + "\n\nTask: " + task}]

    @staticmethod
    def fallback_explanation(result):
        describe = lambda items: ", ".join(f"{c['label']} = {c['value']} ({c['approx_points']:+.1f} points)"
                                           for c in items) or "nothing notable"
        return (f"The model gives a {result['probability']:.1%} chance of a podium "
                f"({'podium' if result['podium'] else 'not podium'}, threshold {result['threshold']:.0%}).\n\n"
                f"Pushed up: {describe(result['up'])}.\n\nPushed down: {describe(result['down'])}.\n\n"
                "These are the values the model relies on, not causes.")

    def explain(self, model_id, values, result, context, facts):
        reply = call(model_id, self.explanation_messages(values, result, context, facts), max_tokens=600)
        if reply["ok"]:
            reply["answer"] = percent_sign(reply["answer"], result["probability"])
        return reply
