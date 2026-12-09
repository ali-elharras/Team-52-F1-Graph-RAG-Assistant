# Milestone 3: F1 Graph-RAG Assistant

A Streamlit app that answers Formula 1 questions from our Milestone 2 knowledge graph and explains
the Milestone 1 podium model. The language model only words the rows that were retrieved. It never
writes Cypher.

```
message -> entities + intent -> session cache -> Cypher template -> Neo4j rows -> LLM wording -> chat
              \-> podium prediction -> form -> saved M1 model + SHAP/LIME -> LLM explanation
                                       (the explanation also gets earlier facts from Neo4j)
```

## How to run

1. **Python 3.14**, then install the libraries:
   ```
   pip install -r milestone3/requirements.txt
   ```
2. **Neo4j.** Start a local instance (Neo4j Desktop) or use Aura, and load the graph with the
   Milestone 2 script `Create_kg.py` (fill `config.txt` with the URI, username and password).
3. **Keys.** Copy `milestone3/secrets.env.example` to `milestone3/secrets.env` and fill in the Neo4j
   connection and a Groq API key (free tier). This file is ignored by git.
4. **Start the app:**
   ```
   cd milestone3
   streamlit run app.py
   ```
   The first run downloads the embedding model `BAAI/bge-small-en-v1.5` (about 130 MB).

The data CSVs must be in `data/raw/` (the same files as Milestone 1).

The report is [Team 52 Milestone 3 Report.pdf](Team%2052%20Milestone%203%20Report.pdf).

## Files

| File | What it does |
|---|---|
| `intents.py` | Rule-based and embedding-similarity intent classifiers |
| `config.py` | Paths and secrets |
| `entities.py` | Finds drivers, teams, circuits, Grand Prix names and seasons |
| `pipeline.py` | Joins the stages, session cache, follow-ups, logging |
| `templates.py` | Parameterised Cypher templates |
| `graph.py` | Runs a template and returns rows and the subgraph |
| `llm.py` | Prompts, Groq calls, fallback when a call fails |
| `features.py`, `export_model.py`, `prediction.py` | Pre-race features, saved model, prediction and explanation |
| `app.py` | Streamlit interface (chat view and prediction view) |
| `eval_intents.py`, `eval_qa.py`, `eval_llm.py` | Evaluation scripts |
| `choose_embedding.py` | Chooses the embedding model and its two thresholds (uses the example sentences only) |
| `export_model.py` | One-off: fits the Milestone 1 model as in the notebook and saves it. The app only loads it |
| `test_system.py`, `test_app.py` | End to end checks |
| `print_sheet.py`, `build_report.py` | Rating sheet and PDF report |
| `data/` | Test sets |
| `assets/` | Logo and car picture shown in the app |
| `results/` | Evaluation outputs |

## Evaluation

Run from inside `milestone3`:

```
python eval_intents.py                      # rules vs embeddings, confusion matrices
python eval_qa.py --tag first               # which stage fails: intent, entity or query
python eval_llm.py --tag first              # three models, zero-shot vs few-shot
python eval_llm.py --tag improved --prompt improved --only-explanations   # before and after
python eval_llm.py --tag final --prompt improved   # current system, makes the rating sheet
python test_system.py                       # every template and the example conversations
python test_app.py                          # both app views without a browser
python print_sheet.py                       # prints the answers for the two human raters
python build_report.py                      # rebuilds "Team 52 Milestone 3 Report.pdf"
```

`eval_llm.py` saves each reply, so a run stopped by the free-tier rate limit continues where it
stopped. Gold facts are never typed by hand: they are the rows returned by the correct template at
evaluation time.

## Knowledge graph

**The graph schema is unchanged from Milestone 2.** No node, relationship or property was added.

- Nodes: Driver, Constructor, Circuit, Season, Status, Race, Result, Qualifying, PitStop
- Relationships: AT_CIRCUIT, IN_SEASON, FOR_RACE, BY_DRIVER, FOR_CONSTRUCTOR, HAS_STATUS

All queries are read-only templates with parameters.

## How the pre-race features are computed

The graph does not hold championship standings, so the model features are computed from the CSVs
(`features.py`), with the same code and leakage rules as Milestone 1:

- One row per driver per race. The Indianapolis 500 and non-starters are removed.
- Grid slot 0 (pit-lane start) is replaced by the number of cars in the race.
- Qualifying: gap to the fastest Q1 time in percent, and grid slot minus qualifying position.
- Driver and team form use only **earlier** races (shifted before any rolling average).
- Championship positions and wins come from the standings **after the previous race of the same
  season**. In the first race of a season they are not available.
- A race the driver took part in uses their real pre-race values. Otherwise the app uses the values
  from the driver's latest race **before that event** (their latest race in the data if the event is
  not in the data) and says so on screen. If there is no earlier race, typical training values are used.

The model is loaded from `artifacts/podium_model.joblib`. The app never trains it. Graph facts shown
beside a prediction only use races strictly before the date of the race being scored.

## Which questions are refused

The assistant covers Grand Prix data from 1950 to 2024. It refuses, without showing a retrieval
trace:

- topics outside Formula 1 (weather, cooking, general knowledge, writing tasks);
- Formula 1 topics that are not in the graph (salaries, tyres, sprint results, lap times and
  fastest laps, safety cars, weather during a race);
- predictions about future championships.

Other cases are not refusals:

- **Unclear wording:** the assistant asks the user to rephrase.
- **A name that fits several people** (for example "Schumacher"): it asks which one.
- **A missing detail** (for example no season for a Grand Prix): it asks for it.
- **A valid question with no rows** (for example a race that was not held): it says the graph has no
  data.
- **A failed model call:** it shows "API connection error" and a direct reading of the retrieved rows.

Every turn is logged to `logs/turns.jsonl` with the intent, entities, template, Cypher, results,
prompt, answer, model, latency and tokens.
