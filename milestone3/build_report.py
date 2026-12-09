"""Builds the Milestone 3 report (PDF). Numbers are read from results/ and from the knowledge graph.

Usage: python build_report.py   (Neo4j must be running)"""
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sklearn.metrics import confusion_matrix

from config import APP_DIR, ARTIFACTS
from entities import Gazetteer
from graph import KnowledgeGraph
from intents import INTENTS
from prediction import FORM, Predictor
from templates import TEMPLATES, choose_template, parameters

OUT = APP_DIR / "results"
TARGET = APP_DIR / "Team 52 Milestone 3 Report.pdf"
BLUE, ORANGE = "#257de0", "#f47230"
MODEL_NAMES = {"openai/gpt-oss-120b": "GPT OSS 120B", "qwen/qwen3.8-27b": "Qwen 3.8 27B", "allam-2-7b": "ALLaM 2 7B"}
SHORT_INTENTS = {"driver_performance": "Driver", "constructor_performance": "Team", "head_to_head": "Head to head",
                 "race_circuit_facts": "Race and circuit", "qualifying_grid": "Qualifying and grid",
                 "pit_stops": "Pit stops", "season_history": "Season history", "data_insights": "Data insights",
                 "podium_prediction": "Podium prediction", "out_of_scope": "Out of scope",
                 "ask_rephrase": "Asked to rephrase"}

styles = getSampleStyleSheet()
H1, H2, BODY = styles["Heading1"], styles["Heading2"], styles["BodyText"]
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8, leading=10)
story = []
H1.spaceBefore = 10
H1.keepWithNext = H2.keepWithNext = 1  # never leave a heading alone at the bottom of a page


def clean(value):
    """The report uses no dashes of any kind, except inside a student ID."""
    if re.fullmatch(r"\d\d-\d{4}", str(value)):
        return str(value)
    return re.sub(r"[\-\u2010-\u2015\u2212]", " ", str(value))


def text(value, style=BODY):
    story.append(Paragraph(clean(value), style))


def bullets(items):
    for item in items:
        story.append(Paragraph(clean(item), BODY, bulletText="•"))


def table(rows, widths):
    data = [[Paragraph(clean(cell).replace("&", "&amp;").replace("<", "&lt;"), SMALL) for cell in row] for row in rows]
    out = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    out.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
                             ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
                             ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.extend([Spacer(1, 4), out, Spacer(1, 8)])


def picture(figure, name, width):
    path = OUT / f"{name}.png"
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    w, h = ImageReader(str(path)).getSize()
    story.extend([Image(str(path), width=width * cm, height=width * cm * h / w), Spacer(1, 6)])


def percent(value):
    return f"{100 * value:.0f}%"


# ---------------------------------------------------------------- figures
def architecture():
    fig, ax = plt.subplots(figsize=(10, 4.9))
    ax.set_xlim(0, 10.1), ax.set_ylim(0.1, 5.0), ax.axis("off")

    def box(x, y, label, color):
        ax.add_patch(FancyBboxPatch((x, y), 1.6, 1.0, boxstyle="round,pad=0.03", fc=color, ec="#555555"))
        ax.text(x + 0.8, y + 0.5, label, ha="center", va="center", fontsize=8.5)

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "->", "color": "#444444"})

    def note(x, y, label, align="left"):
        ax.text(x, y, label, fontsize=8, color="#444444", ha=align, va="center")

    xs = [0.05, 2.15, 4.25, 6.35, 8.4]
    top = ["Chat\nthe question", "1. Preprocessing\nnames, intent,\nsession memory",
           "2. Retrieval\nfixed Cypher\ntemplate", "3. Language model\nwords the rows",
           "4. Interface\nanswers and\nretrieval trace"]
    bottom = ["Prediction form\nvalues from the\nMilestone 1 files\nor typed",
              "Saved Milestone 1\npodium model", "SHAP and LIME\ncalculated live",
              "Language model\nexplains", "Prediction view\nresult, plots and\nexplanation"]
    for x, a, b in zip(xs, top, bottom):
        box(x, 3.7, a, "#e3eefb")
        box(x, 0.35, b, "#fdebdd")
    for left, right in zip(xs, xs[1:]):
        arrow((left + 1.65, 4.2), (right - 0.05, 4.2))
        arrow((left + 1.65, 0.85), (right - 0.05, 0.85))
    note(0.05, 4.9, "Question path")
    note(0.05, 0.12, "Prediction path")
    box(4.25, 2.05, "Neo4j\nknowledge graph\n(one, shared)", "#dff3e4")
    arrow((4.8, 3.65), (4.8, 3.12))
    arrow((5.3, 3.12), (5.3, 3.65))
    note(4.72, 3.38, "query", "right")
    note(5.38, 3.38, "rows")
    arrow((5.9, 2.3), (7.1, 1.42))
    note(6.65, 2.1, "earlier facts, fetched\nwith the same templates")
    arrow((2.55, 3.65), (0.95, 1.42))
    note(1.9, 2.55, "prediction request")
    return fig


def confusion(predictions):
    labels = INTENTS + ["ask_rephrase"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    for ax, (column, title) in zip(axes, [("rule_based", "Rules"), ("embedding", "Embedding"),
                                          ("hybrid", "Both together (used)")]):
        matrix = confusion_matrix(predictions.intent, predictions[column], labels=labels)[:len(INTENTS)]
        ax.imshow(matrix, cmap="Blues", vmin=0)
        for (i, j), value in np.ndenumerate(matrix):
            if value:
                ax.text(j, i, value, ha="center", va="center", fontsize=8,
                        color="white" if value > matrix.max() / 2 else "black")
        ax.set_title(title, fontsize=11)
        ax.set_xticks(range(len(labels)), range(1, len(labels) + 1), fontsize=8)
        ax.set_yticks(range(len(INTENTS)), [f"{i}. {SHORT_INTENTS[n]}" for i, n in enumerate(INTENTS, 1)]
                      if ax is axes[0] else [""] * len(INTENTS), fontsize=9)
        ax.set_xlabel("what the system chose", fontsize=8)
    axes[0].set_ylabel("true question type", fontsize=9)
    plt.tight_layout()
    return fig


def bars(panels, series, colours):
    """One small chart per measure. panels: {title: [[value per model] per series]}."""
    models = list(MODEL_NAMES.values())
    fig, axes = plt.subplots(1, len(panels), figsize=((5.2 if len(panels) < 3 else 3.8) * len(panels), 3.2), squeeze=False)
    for ax, (title, values) in zip(axes[0], panels.items()):
        for k, (name, color) in enumerate(zip(series, colours)):
            positions = [i + (k - 0.5) * 0.38 for i in range(len(models))]
            drawn = ax.bar(positions, values[k], width=0.36, color=color, label=name)
            ax.bar_label(drawn, [percent(v) for v in values[k]], fontsize=8, padding=2)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(len(models)), models, fontsize=8)
        ax.set_ylim(0, 1.12)
        ax.set_yticks([])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.08), fontsize=9)
    plt.tight_layout()
    return fig


graph, gaz = KnowledgeGraph(), Gazetteer()
predictor = Predictor(gaz)

# ---------------------------------------------------------------- title
text("Team 52: Formula 1 Graph RAG Assistant", styles["Title"])
table([["ID", "Name"], ["58-7882", "Ali Amr Hassan Elharras"], ["58-3014", "Ahmed Hany Ibrahim Elhussieny Mashaal"],
       ["58-1804", "Marwan Yasser Fahmy Gaber Mohamed"], ["58-1753", "Ahmed Mohamed Sayed Ahmed Abdelghaffar"]], [3, 8])
text("Our assistant answers Formula 1 questions using the knowledge graph from Milestone 2. It also predicts if a "
     "driver will finish on the podium, using the model from Milestone 1, and explains that prediction. The graph and "
     "the model give the facts. The language model only turns the facts into sentences. It never writes database "
     "queries.")

text("1. How the system works", H1)
picture(architecture(), "architecture", 17.5)
text("A question goes through four steps: preprocessing, retrieval, language model, interface. The language model "
     "never reads the graph itself. It only gets the rows that the query returned. If something is unclear, missing "
     "or out of scope, the chat replies straight away, and if the query returns no rows it says the graph has no "
     "data. In both cases no model is called. The prediction path is separate. Its form can also be filled by hand. "
     "Both paths use the same graph. We did not change the Milestone 2 graph. Championship standings are not in the "
     "graph, so the prediction features are calculated from the Milestone 1 data files.")

# ---------------------------------------------------------------- 2
text("2. Questions the assistant can answer", H1)
EXAMPLES = [
    ("driver_performance", "Driver. Circuit and season are optional.", "How many podiums did Charles Leclerc get in 2022?"),
    ("constructor_performance", "Team. Years are optional.", "How reliable was Williams between 2014 and 2021?"),
    ("head_to_head", "Two drivers. Team is optional.", "Who finished ahead more often, Norris or Ricciardo at McLaren?"),
    ("race_circuit_facts", "Grand Prix and year, or a circuit.", "Who won the 2019 German Grand Prix?"),
    ("qualifying_grid", "Year or circuit. Driver is optional.", "Which driver gained the most places from the grid at Monza in 2021?"),
    ("pit_stops", "Grand Prix and year. Driver is optional.", "What was the fastest pit stop at the 2023 Qatar Grand Prix?"),
    ("season_history", "One season or two seasons.", "Which drivers changed teams between 2020 and 2021?"),
    ("data_insights", "Driver, team, circuit or years, all optional.", "How often does the pole sitter win at Monaco?"),
]
rows = [["Question type", "What it needs", "Example", "Result (first row)"]]
for intent, needs, question in EXAMPLES:
    entities = gaz.extract(question)[0]
    first = graph.run(choose_template(intent, question, entities), parameters(entities))[0][0]
    rows.append([SHORT_INTENTS[intent], needs, question,
                 ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in first.items())])
example = "Predict Norris at the 2024 Miami Grand Prix"
values, _, _ = predictor.prefill(gaz.extract(example)[0], example)
result = predictor.predict(values)
rows.append(["Podium prediction", "Driver. Race and pre race details are optional.", example,
             f"Opens the filled in form. The model then gives {100 * result['probability']:.1f}%, "
             f"{'podium' if result['podium'] else 'not podium'}"])
rows.append(["Out of scope", "Nothing", "What is the weather in Cairo today?", "A polite refusal"])
table(rows, [2.8, 3.8, 4.8, 6.2])
text(f"Behind these there are {len(TEMPLATES)} fixed Cypher queries. User text is only passed in as query parameters. "
     "Every query ends with a total or a limit, so the model gets a small input. Most queries follow two or more steps "
     "in the graph (driver to result to race to circuit). Several need more than one name, for example two drivers. "
     "Six of the ten types are new compared with the five Milestone 2 queries: race "
     "and circuit, qualifying and grid, pit stops, data insights, podium prediction and out of scope.")

# ---------------------------------------------------------------- 3
text("3. Understanding the question", H1)
text("<b>Question type.</b> We built two methods from the same example sentences. <b>Rules</b> look for keywords, "
     "patterns and paraphrase patterns. <b>Embedding</b> finds the closest example by meaning, using the BAAI bge small model (it did better than "
     "all MiniLM L6 v2 on our examples). Names, places and years are hidden first, so only the wording counts. If the "
     "closest match is weak or two types are very close, the embedding gives no answer. A message is never marked out "
     "of scope by similarity alone: if it has an F1 name or word, the rules must agree, otherwise we ask to "
     "rephrase. Things the graph does not hold (for example tyres, salaries or lap times) are refused by a word "
     "list. A follow up that does not name a new question type keeps the last one.")
rows = [["Run", "Test questions", "Rules", "Embedding", "Both together"]]
for label, name in [("1. First try", "intent_summary_first_run"), ("2. More examples and phrases", "intent_summary_first_test"),
                    ("3. Rules as backup, places hidden", "intent_summary")]:
    s = pd.read_csv(OUT / f"{name}.csv").set_index("classifier")
    rows.append([label, int(s.questions.iloc[0]), percent(s.accuracy["rule_based"]), percent(s.accuracy["embedding"]),
                 percent(s.accuracy["hybrid"]) if "hybrid" in s.index else "not built yet"])
table(rows, [6, 3, 2.5, 2.8, 3.2])
text("Run 1 used 64 questions. Runs 2 and 3 use 61 new questions that are worded differently from the examples. The "
     "changes in run 3 came from problems we saw in other tests, but the 61 questions are the same, so read the last "
     "number as slightly optimistic.")
predictions = pd.read_csv(OUT / "intent_predictions.csv")
story.append(Paragraph("Confusion matrices for run 3. Column numbers match the row numbers, and column 11 means the "
                       "system asked the user to rephrase.", SMALL))
picture(confusion(predictions), "confusion", 18)
summary = pd.read_csv(OUT / "intent_summary.csv").set_index("classifier")
text(f"<b>We use both together:</b> the embedding answers first, and the rules answer when it is unsure. It scores "
     f"highest ({percent(summary.accuracy['hybrid'])}) and sends only {int(summary.wrong_route['hybrid'])} question to "
     "the wrong type.")
text("<b>Names.</b> Drivers, teams, circuits, Grand Prix names and years are found using the same data files as the "
     "graph. Short names such as redbull work. If a name fits more than one driver (Schumacher), or something needed is "
     "missing, the assistant asks. It remembers the last question, so \"And in 2020?\" or \"What about Norris?\" works. "
     "The remembered values are shown on screen.")

# ---------------------------------------------------------------- 4
text("4. Language model answers", H1)
text("We compared three models from the Groq free tier: a large one (GPT OSS 120B), a medium one (Qwen 3.8 27B) and a "
     "small one (ALLaM 2 7B). All got the same prompt and the same rows. The prompt has a role (a careful Formula 1 "
     "statistician), the context (question, type, names, rows and what the data covers) and the task (use only the "
     "context, copy numbers exactly, say when it is not enough).")
bullets(["<b>Correct facts</b> (answer correctness): how many of the asked numbers and names from the graph are in the answer.",
         "<b>Nothing added</b> (faithfulness): share of answers with no number, driver or team that was not given.",
         "<b>Refusal</b> (out of scope refusal): share of out of scope questions the model declines.",
         "<b>Factors named</b> (explanation fidelity): share of the three biggest model factors that the explanation mentions."])
answers = pd.read_csv(OUT / "llm_answers_first.csv")
same = answers[answers.intent != "podium_prediction"].copy()  # few shot is not used for explanations
for column in ("faithful", "refused"):
    same[column] = same[column].astype("boolean").astype("Float64")
first = same.groupby(["model", "style"])[["correctness", "faithful", "refused", "causal_language", "latency",
                                           "input_tokens", "output_tokens"]].mean()
panels = {title: [[first.loc[(m, style), column] for m in MODEL_NAMES] for style in ("zero_shot", "few_shot")]
          for title, column in [("Correct facts", "correctness"), ("Nothing added", "faithful")]}
text("Without examples (zero shot) or with three example answers (few shot)", H2)
text(f"Both styles ran on the same {same['item'].nunique()} questions and rows: 32 graph questions and 4 out of scope "
     "questions. Here the out of scope ones are sent to the models to see if they decline. In the app they are refused "
     "before any model is called.")
picture(bars(panels, ["Zero shot", "Few shot"], [BLUE, ORANGE]), "zero_vs_few", 17.5)
gain = [first.loc[(m, "few_shot"), "input_tokens"] - first.loc[(m, "zero_shot"), "input_tokens"] for m in MODEL_NAMES]
text("Examples helped the small model a little: more correct facts and fewer added ones. The two bigger models were "
     "already near perfect, and with examples they were slightly less complete. Examples cost about "
     f"{min(gain):.0f} to {max(gain):.0f} extra input tokens per question.")
rows = [["Model", "Prompt", "Correct facts", "Nothing added", "Refusal", "Causal wording", "Mean seconds",
         "Mean input tokens", "Mean output tokens"]]
for model, name in MODEL_NAMES.items():
    for style, label in [("zero_shot", "Zero shot"), ("few_shot", "Few shot")]:
        r = first.loc[(model, style)]
        rows.append([name, label, percent(r.correctness), percent(r.faithful), percent(r.refused),
                     percent(r.causal_language), f"{r.latency:.2f}", f"{r.input_tokens:.0f}", f"{r.output_tokens:.0f}"])
table(rows, [3, 1.9, 1.8, 1.8, 1.7, 1.7, 1.7, 1.8, 1.8])

before = pd.read_csv(OUT / "llm_answers_first.csv")
before = before[before.intent == "podium_prediction"]
after = pd.read_csv(OUT / "llm_answers_improved.csv")
panels = {title: [[d[d.model == m][column].astype(float).mean() for m in MODEL_NAMES] for d in (before, after)]
          for title, column in [("Factors named", "explanation_fidelity"), ("Nothing added", "faithful"),
                                ("Causal wording (lower is better)", "causal_language")]}
text("Improving the weakest result", H2)
text("The weakest result in the first run was <b>factors named</b>: the small model skipped big factors. We changed "
     "the explanation prompt to list the main factors in order, with their direction and size, and to give the exact "
     "probability. Same five cases before and after:")
picture(bars(panels, ["Before", "After"], [BLUE, ORANGE]), "before_after", 18)
text("All three models now name the factors better, and the other two measures did not get worse. The cost is a longer "
     "prompt and a longer answer. With only five cases, one answer moves a score a lot, so these numbers are a rough "
     "guide. The small model still misreads some sizes (for example 0.6 written as 6), so it is not the default. "
     "We also found two mistakes in our own scoring: it asked for facts the question did not need, and it joined words written with a "
     "special hyphen. We fixed both and scored the same saved answers again before choosing what to improve.")

text("Human ratings", H2)
text("Two people rate every model on four questions of each type (120 answers) from 1 to 5 for how natural they "
     "sound: 1 unreadable, 2 hard to follow, 3 clear enough but awkward, 4 clear with small flaws, 5 natural. They "
     "also mark answers that present a factor as a cause. The rated answers come from a later run of the "
     "system, with the improved explanation prompt. After the rating we made small "
     "fixes to the app. The sheet is results/qualitative_sheet_final.csv.")
sheet = pd.read_csv(OUT / "qualitative_sheet_final.csv", encoding="utf-8-sig")
rated = sheet.dropna(subset=["rater1_fluency_1to5", "rater2_fluency_1to5"])
if len(rated):
    rows = [["Model", "Rater 1 mean", "Rater 2 mean", "Answers marked causal", "Answers rated"]]
    for model, name in MODEL_NAMES.items():
        r = rated[rated.model == model]
        rows.append([name, f"{r.rater1_fluency_1to5.mean():.2f}", f"{r.rater2_fluency_1to5.mean():.2f}",
                     int((r.rater_causal_flag_yes_no.astype(str).str.lower() == "yes").sum()), len(r)])
    table(rows, [4, 3, 3, 4, 3])
    text("Qwen got the best scores from both raters, and GPT OSS 120B came second. The app opens with these two side "
         "by side. GPT OSS 120B is the first one and writes the explanations by default, because it added nothing that "
         "was not given in any run. Qwen is close to it on the automatic checks and reads better.")
else:
    text("<b>[To be filled in by hand: the answers have not been rated yet.]</b>")

# ---------------------------------------------------------------- 5
text("5. Podium prediction", H1)
text("Milestone 1 kept its model inside the notebook, so a one time script rebuilt the same logistic regression, "
     "with the same data, preparation and settings, and saved it to a file. The app only loads it. It says PODIUM when the probability is at "
     "least 28.4%, the cut chosen in Milestone 1. SHAP and LIME are calculated live, set up as in Milestone 1. "
     "The explanation gets the form values, the biggest SHAP factors up and down, the most important factors overall, and graph facts from races before the scored "
     "race only. It must not call any factor a cause.")
text("The user can ask in the chat (the form opens filled in, with values the user did not give shown in gray) or "
     "fill the form by hand. A missing value, or a value outside the range, gets a clear message and no probability. "
     "The limits follow what is possible in modern Formula 1, based on the data since 2003, with room above the "
     "highest values seen where more is possible:")
seen = pd.read_csv(ARTIFACTS / "feature_ranges.csv", index_col=0)
number = lambda v: ("minus " if v < 0 else "") + f"{abs(v):g}"
rows = [["Form field", "Input", "Allowed", "Seen in the data"]]
for key, (label, kind, low, high, _, optional) in FORM.items():
    rows.append([label, ("whole number" if kind == "int" else "decimal") + (", or not available" if optional else ""),
                 f"{number(low)} to {number(high)}",
                 f"{number(round(seen.min_2003[key], 1))} to {number(round(seen.max_2003[key], 1))}"])
table(rows, [7, 4.8, 2.9, 2.9])
items = json.loads((APP_DIR / "data" / "llm_questions.json").read_text(encoding="utf-8"))
text("We tested five driver and race cases, with both podium and not podium predictions:")
rows = [["Test case", "Probability", "Prediction", "Real finish", "Biggest factors (percentage points)"]]
for item in [i for i in items if i["intent"] == "podium_prediction"]:
    values, _, context = predictor.prefill(gaz.extract(item["question"])[0], item["question"])
    result = predictor.predict(values)
    rows.append([item["question"].replace("Predict ", ""), f"{100 * result['probability']:.1f}%",
                 "Podium" if result["podium"] else "Not podium", f"P{context['actual_finish']}",
                 ". ".join(f"{c['label']}: {'up' if c['approx_points'] > 0 else 'down'} {abs(c['approx_points']):.1f}"
                           for c in result["contributions"][:3])])
table(rows, [4.6, 2, 2, 1.6, 7.4])

# ---------------------------------------------------------------- 6
text("6. The app", H1)
text("The app is built with Streamlit and has two pages. The <b>chat page</b> keeps the conversation, shows two chosen "
     "models side by side, shows what it remembers, and can show how each answer was found: question type, names, a "
     "drawing of the nodes and links with tables, the query, its parameters and the rows. Refusals show none of this. "
     "If a model call fails it shows \"API connection error\" and the facts straight from the graph. The "
     "<b>prediction page</b> shows the probability, the decision, the real finish when known, the SHAP and LIME plots "
     "next to the explanation, and the graph facts used. Every turn is saved to a log file.")

# ---------------------------------------------------------------- 7
text("7. Testing and mistakes", H1)
a, b = pd.read_csv(OUT / "qa_results_first.csv"), pd.read_csv(OUT / "qa_results_improved.csv")
kinds = {"normal": "Normal questions", "follow_up": "Follow ups", "ambiguous": "Unclear names", "missing": "Missing detail",
         "out_of_scope": "Out of scope", "empty": "No data", "prediction": "Prediction request"}
rows = [["Kind of test", "Questions", "Passed first time", "Passed after fixes"]]
for key, label in kinds.items():
    rows.append([label, int((a.type == key).sum()), int(a[a.type == key].passed.sum()), int(b[b.type == key].passed.sum())])
rows.append(["Total", len(a), int(a.passed.sum()), int(b.passed.sum())])
table(rows, [6, 3, 4, 4])
text("The correct answer for each question is whatever the right query returns when the test runs. The fixes were "
     "made after seeing these failures, so the second score is kinder than new questions would give.")
table([["Where it failed", "Example", "What went wrong", "Now"],
       ["Intent", "\"Who won in Monaco in 2019?\"", "The circuit name pushed it to qualifying.", "Fixed: places are hidden."],
       ["Intent", "\"Hamilton's fastest lap at Monza\"", "Answered with grid and finish. The graph has no lap times.", "Fixed: refused."],
       ["Intent", "\"How many points did he score in 2019?\"", "\"He\" hid the driver.", "Fixed: the remembered name is used."],
       ["Intent", "\"Does Leclerc do better at home?\"", "Read as a comparison of two drivers.", "Open"],
       ["Intent", "\"Who has won most often at Monza?\"", "Asks the user to rephrase.", "Open"],
       ["Entity", "\"How many wins does Hill have?\"", "\"hill\" is also the code of an old team.", "Fixed: the driver comes first."],
       ["Entity", "\"2019 Brazil Grand Prix\"", "Only \"Brazilian\" was known.", "Fixed: country names added."],
       ["Query", "\"Which teams had the most mechanical retirements?\"", "Sorted by rate, not by count, so the model named the wrong team.", "Fixed: a count query."],
       ["Model misread the rows", "Albon, 2022 British Grand Prix (ALLaM)", "Wrote a 0.2% chance as 22%.", "Better after the new prompt."],
       ["Hallucination", "Full results of the 2021 Abu Dhabi race (ALLaM)", "Added drivers that were not in the rows.", "Open for the small model."]],
      [2.8, 4.8, 5.8, 4.1])

# ---------------------------------------------------------------- 8, 9
text("8. Other problems we fixed", H1)
bullets(["\"Williams\" and \"McLaren\" were read as drivers. Full driver names are now matched first, then teams and circuits.",
         "Some drawings showed fewer records than the answer. Each drawing now matches its rows.",
         "A prediction request such as \"qualified 3rd with 2 wins this season\" was ignored. These details now fill the form.",
         "Choosing the same model twice showed one answer. The two boxes now always differ.",
         "Some explanations spelled numbers as words, which is hard to read. The prompt now asks for digits.",
         "For a past race the driver did not enter, the form used their later values. It now uses only values "
         "from before that race.",
         "\"And their reliability?\" repeated the points answer. A follow up can now change what is asked.",
         "After asking which driver was meant, the form lost the typed grid position and wins. It now keeps them.",
         "An explanation could give the probability in percentage points. The app now corrects this to a percent."])
text("9. What it still cannot do", H1)
bullets(["The data ends in 2024 and has no sprint results, lap times, tyres or weather. Season leaders are sums of race "
         "points, not the official championship table.",
         "It handles one question type at a time and only the question families it has queries for. Unusual wording gets "
         "a request to rephrase, and some unrelated questions get that instead of a refusal. "
         "A few that use racing words even get an answer, for example \"How do I fix my car engine?\".",
         "Grid position and grid penalty are closely linked, so their separate effects can look strange. A factor shows "
         "what the model relied on, not what caused the result.",
         "If the driver did not race in the chosen event, the form uses their values from their latest race before it "
         "and says so.",
         "The automatic checks look at numbers and names, so they can miss a sentence that swaps two correct values.",
         "Further work: more question families, a larger set of new test questions, a check that matches each "
         "number to the right name, and championship standings in the graph."])

SimpleDocTemplate(str(TARGET), pagesize=A4, leftMargin=1.4 * cm, rightMargin=1.4 * cm, topMargin=1.4 * cm,
                  bottomMargin=1.4 * cm, title="Team 52 Milestone 3 Report").build(story)
print("written", TARGET)
