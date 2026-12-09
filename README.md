# Team 52 Formula 1 Graph RAG Assistant (Milestone 3)

## The project

We built an assistant that answers Formula 1 questions using the Neo4j knowledge graph from Milestone 2, and that predicts and explains podium results using our Milestone 1 model.

For a question, the assistant finds the names and the question type, runs a fixed Cypher query on the graph, and gives only the retrieved rows to a language model. The model turns the rows into a short answer and never writes queries. For a prediction, the saved Milestone 1 model gives the podium probability, SHAP and LIME show what it relied on, and a language model explains it in plain words without calling anything a cause. The app is built with Streamlit and has a chat view and a prediction view.

## Results

* **Question types:** the assistant handles 10 types, including a podium prediction type and an out of scope type. It is backed by 37 Cypher templates.
* **Understanding the question:** on 61 new test questions, our rule based method scored 79% and our embedding method scored 87%. Using both together, the embedding first and the rules as backup, scored 93%. That is the method we use. The test questions were also used while fixing problems, so this number is slightly optimistic.
* **Question answering test:** 39 of 39 questions passed after fixes (34 passed on the first try). The test covers normal questions, follow ups, unclear names, missing details, out of scope questions and empty results.
* **Language models:** we compared GPT OSS 120B, Qwen 3.8 27B and ALLaM 2 7B on the same prompts and rows. The two larger models got 97% to 100% of the facts right. The small model got 88% without examples and 93% with examples.
* **Better explanations:** we changed the explanation prompt after our first run. The share of main factors named in the explanation went from 87% to 100% for GPT OSS 120B and Qwen, and from 60% to 87% for ALLaM.
* **Human ratings:** two people rated 120 answers from 1 to 5. GPT OSS 120B scored about 3.9, Qwen about 4.5 and ALLaM about 2.9. GPT OSS 120B is our default model because it never added a fact that was not in the data in our explanation tests, and Qwen is shown beside it in the chat.
* **Podium prediction:** the app says podium when the probability is at least 28.4%. On five test races (three podium, two not), it matched the real result every time.
* **Limits:** the data ends in 2024 and has no lap times, tyres or weather. A few questions with unusual wording still get a request to rephrase. The report lists our open problems.

Everything is in the [milestone3](milestone3) folder. Start with [milestone3/README.md](milestone3/README.md) to see how to run the app. Our report is [milestone3/Team 52 Milestone 3 Report.pdf](<milestone3/Team 52 Milestone 3 Report.pdf>).
