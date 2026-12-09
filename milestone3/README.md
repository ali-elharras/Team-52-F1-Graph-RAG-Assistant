# Milestone 3: Formula 1 Graph RAG Assistant

Our app answers Formula 1 questions using the Neo4j knowledge graph from Milestone 2. It also predicts whether a driver finishes on the podium with our Milestone 1 model, and explains that prediction in plain words. The language model only turns the facts we retrieve into sentences. It never writes Cypher.

The pipeline for a question is: the message, then the names and the question type, then our session memory, then a fixed Cypher template, then the rows from Neo4j, then the language model, then the chat. A prediction request goes to a separate path: the form, the saved Milestone 1 model, SHAP and LIME, and then the language model explanation. That explanation also gets earlier facts from the same graph.

## How to run

1. Use Python 3.14 and install the libraries listed in requirements.txt with pip.
2. Start Neo4j. We used Neo4j Desktop. Fill in config.txt (in the main folder) with your URI, username and password, then run Create_kg.py to load the graph.
3. Copy secrets.env.example to secrets.env in this folder. Fill in the Neo4j details and a free Groq API key. Git ignores this file, so the keys never reach the repository.
4. From this folder, run: streamlit run app.py

The first run downloads the embedding model (about 130 MB). The data files are in data/raw in the main folder.

The report is Team 52 Milestone 3 Report.pdf, in this folder.

## Files

Main code:
* intents.py: the rule based and embedding intent classifiers.
* entities.py: finds drivers, teams, circuits, Grand Prix names and seasons.
* pipeline.py: connects the stages, the session memory, follow ups and the log.
* templates.py: the parameterised Cypher templates.
* graph.py: runs a template and returns the rows and the subgraph.
* llm.py: the prompts, the Groq calls and the fallback when a call fails.
* features.py, export_model.py, prediction.py: the pre race features, the saved model, and the prediction with its explanation.
* app.py: the Streamlit app with the chat view and the prediction view.
* config.py: paths and secrets.

Evaluation and tests:
* eval_intents.py, eval_qa.py, eval_llm.py: our evaluation scripts.
* choose_embedding.py: picks the embedding model and its two thresholds, using only the example sentences.
* test_system.py, test_app.py: end to end checks.
* print_sheet.py: prints the answers for the two human raters.
* build_report.py: builds the PDF report.

Folders:
* data: our test sets.
* results: the evaluation outputs.
* artifacts: the saved Milestone 1 model and its files.
* assets: the logo and car pictures shown in the app.

Each evaluation script explains its options at the top of the file. Run them from this folder. eval_llm.py saves every answer, so a run stopped by the free tier limit continues where it stopped. We never type the gold facts by hand. They are the rows that the correct template returns when the test runs.

## Knowledge graph

The graph schema is unchanged from Milestone 2. We did not add any node, relationship or property.

* Nodes: Driver, Constructor, Circuit, Season, Status, Race, Result, Qualifying, PitStop.
* Relationships: AT_CIRCUIT, IN_SEASON, FOR_RACE, BY_DRIVER, FOR_CONSTRUCTOR, HAS_STATUS.

All queries are read only templates with parameters.

## How the pre race features are computed

The graph does not hold championship standings, so we compute the model features from the Milestone 1 CSV files in features.py, with the same code and the same leakage rules as Milestone 1.

* One row per driver per race. We remove the Indianapolis 500 and drivers who did not start.
* A pit lane start (grid slot 0) is replaced by the number of cars in the race.
* Qualifying features are the gap to the fastest Q1 time in percent, and the grid slot minus the qualifying position.
* Driver and team form use only earlier races.
* Championship positions and wins come from the standings after the previous race of the same season. They are not available in the first race of a season.
* If the driver took part in the chosen race, the form uses their real pre race values. Otherwise it uses their values from their latest race before that event, and the app says so on the screen.

The app loads the model from artifacts/podium_model.joblib and never trains it. The graph facts shown beside a prediction only use races before the date of the race being scored.

## Which questions are refused

The assistant covers Grand Prix data from 1950 to 2024. It refuses these questions, and it shows no retrieval trace for them:

* Topics outside Formula 1, such as weather, cooking, general knowledge and writing tasks.
* Formula 1 topics that are not in the graph, such as salaries, tyres, sprint results, lap times, fastest laps, safety cars and weather during a race.
* Predictions about future championships.

These cases are not refusals:

* If the wording is unclear, the assistant asks the user to rephrase.
* If a name fits several people, such as Schumacher, it asks which one.
* If a detail is missing, such as the season for a Grand Prix, it asks for it.
* If a valid question has no rows, it says the knowledge graph has no data.
* If a model call fails, it shows "API connection error" and a direct reading of the retrieved rows.

Every turn is saved in logs/turns.jsonl with the intent, entities, template, Cypher, results, prompt, answer, model, latency and token counts.
