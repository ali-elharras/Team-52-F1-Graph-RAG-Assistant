"""Streamlit application (section 5): chat view and prediction view.
Run:  streamlit run app.py"""
import math

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import shap
import streamlit as st

import llm
from config import APP_DIR
from graph import KnowledgeGraph
from pipeline import Assistant, log_turn, new_session
from prediction import FORM, Predictor

LOGO, CAR = str(APP_DIR / "assets" / "f1_logo.png"), str(APP_DIR / "assets" / "f1_car.webp")

st.set_page_config(page_title="F1 Graph-RAG Assistant", page_icon=LOGO, layout="wide")
st.logo(LOGO, size="large")


def header(title):
    left, right = st.columns([3, 1], vertical_alignment="center")
    left.title(title)
    right.image(CAR, width="stretch")


@st.cache_resource(show_spinner="Loading data and models...")
def load():
    assistant = Assistant(graph=KnowledgeGraph())
    return assistant, Predictor(assistant.gazetteer)


assistant, predictor = load()
state = st.session_state
state.setdefault("session", new_session())
state.setdefault("history", [])
state.setdefault("view", "Chat")
state.setdefault("prefill", None)
state.setdefault("version", 0)  # a new version resets the form widgets to the newly loaded values
RACES = assistant.gazetteer.races


def load_form(entities, message="", from_chat=False):
    """Fill the prediction form from a driver and a race (taken from the chat, or picked in the boxes)."""
    state.version += 1
    if not entities:
        state.prefill = None
        return
    values, supplied, context = predictor.prefill(entities, message)
    year, grand_prix = entities.get("year"), entities.get("grand_prix")
    if context.get("raceId"):  # also covers a race named by its circuit
        race = RACES[RACES.raceId == context["raceId"]].iloc[0]
        year, grand_prix = int(race.year), race["name"]
    state.prefill = {"values": values, "supplied": supplied, "context": context, "from_chat": from_chat,
                     "driver": context.get("driverId"), "year": year, "grand_prix": grand_prix}


def boxes_changed(version):
    """The user picked another driver, season or Grand Prix: load the values for that choice."""
    driver, year, grand_prix = (state[f"{k}_{version}"] for k in ("driver", "year", "grand_prix"))
    if year and grand_prix not in set(RACES[RACES.year == year]["name"]):
        grand_prix = None
    entities = {"drivers": [driver]} if driver is not None else {}
    entities.update({k: v for k, v in (("year", year), ("grand_prix", grand_prix)) if v})
    load_form(entities)


if state.pop("go_to_prediction", False):
    state.view = "Prediction"

view = st.sidebar.radio("View", ["Chat", "Prediction"], key="view")


# ====================================================================== chat view
def draw_subgraph(subgraph):
    nodes = {n["id"]: n for n in subgraph["nodes"]}
    g = nx.DiGraph()
    g.add_nodes_from(nodes)
    for e in subgraph["edges"]:
        g.add_edge(e["source"], e["target"], type=e["type"])
    colours = {"Driver": "#7cb5ec", "Race": "#f7a35c", "Result": "#90ed7d", "Constructor": "#e4a0f7",
               "Circuit": "#f45b5b", "PitStop": "#f7e45c", "Season": "#aaaaaa", "Qualifying": "#80e0d0"}
    fig, ax = plt.subplots(figsize=(11, 6))
    pos = nx.spring_layout(g, seed=3, k=1.3)
    nx.draw_networkx_nodes(g, pos, ax=ax, node_size=900,
                           node_color=[colours.get(nodes[n]["label"], "#dddddd") for n in g])
    nx.draw_networkx_edges(g, pos, ax=ax, arrows=True, node_size=900, edge_color="#888888")
    nx.draw_networkx_labels(g, pos, ax=ax, labels={n: nodes[n]["name"] for n in g}, font_size=7)
    nx.draw_networkx_edge_labels(g, pos, ax=ax, edge_labels={(u, v): d["type"] for u, v, d in g.edges(data=True)},
                                 font_size=6)
    ax.axis("off")
    st.pyplot(fig)
    plt.close(fig)
    st.markdown("**Nodes**")
    st.dataframe(pd.DataFrame([{"node": n["name"], "label": n["label"]} for n in nodes.values()]), hide_index=True)
    st.markdown("**Edges**")
    st.dataframe(pd.DataFrame([{"from": nodes[e["source"]]["name"], "relationship": e["type"],
                                "to": nodes[e["target"]]["name"]} for e in subgraph["edges"]]), hide_index=True)
    st.markdown("**Relationship statements**")
    statements = sorted({f"({nodes[e['source']]['label']})-[:{e['type']}]->({nodes[e['target']]['label']})"
                         for e in subgraph["edges"]})
    st.code("\n".join(statements))


def show_trace(turn):
    with st.expander("Retrieval trace"):
        st.markdown(f"**Intent:** `{turn['intent']}`  |  **Template:** `{turn['template']}`")
        st.markdown("**Entities**")
        st.json(assistant.gazetteer.describe(turn["entities"]))
        if turn.get("subgraph") and turn["subgraph"]["edges"]:
            st.markdown("**Retrieved subgraph**")
            draw_subgraph(turn["subgraph"])
        elif turn.get("rows") and len(turn["rows"]) == 1:
            st.markdown("**Retrieved value**")
            st.write(turn["rows"][0])
        st.markdown("**Cypher**")
        st.code(turn["cypher"], language="cypher")
        st.markdown("**Parameters**")
        st.json(turn["parameters"])
        st.markdown("**Raw results**")
        st.json(turn["rows"])


def show_item(item):
    with st.chat_message(item["role"]):
        if item["role"] == "user":
            st.write(item["text"])
            return
        turn = item["turn"]
        if item.get("answers"):
            for column, answer in zip(st.columns(len(item["answers"])), item["answers"]):
                with column:
                    st.caption(answer["model"])
                    if not answer["ok"]:
                        st.error(llm.API_ERROR)
                    st.markdown(answer["answer"])
        else:
            st.write(turn["text"])
        if turn["kind"] in ("answer", "no_data") and turn.get("cypher"):
            show_trace(turn)


if view == "Chat":
    header("F1 Graph-RAG Assistant")
    first = st.sidebar.selectbox("Model A", llm.MODELS, index=0)
    second = st.sidebar.selectbox("Model B", [m for m in llm.MODELS if m != first])
    few_shot = st.sidebar.toggle("Few-shot prompt", value=True)
    if st.sidebar.button("Clear conversation"):
        state.session, state.history = new_session(), []
        st.rerun()

    st.sidebar.subheader("Entity cache")
    cache = state.session["cache"]
    st.sidebar.json({"intent": cache["intent"], **assistant.gazetteer.describe(cache["entities"])})

    for item in state.history:
        show_item(item)

    if message := st.chat_input("Ask about Formula 1, or ask for a podium prediction"):
        state.history.append({"role": "user", "text": message})
        with st.spinner("Searching the knowledge graph..."):
            turn = assistant.handle(message, state.session)
            answers = []
            if turn["kind"] == "answer":
                answers = [assistant.answer(turn, model, few_shot) for model in (first, second)]
        log_turn(turn, answers, message)
        state.history.append({"role": "assistant", "turn": turn, "answers": answers})
        if turn["kind"] == "prediction":
            # after a clarifying question, the details are in the original question as well as in the reply
            asked = turn["message"]
            load_form(turn["entities"], message if asked == message else f"{asked} {message}", from_chat=True)
            state.go_to_prediction = True
        st.rerun()

# ====================================================================== prediction view
else:
    header("Podium prediction")
    model_id = st.sidebar.selectbox("Explanation model", llm.MODELS, index=0)
    prefill = state.prefill
    context = prefill["context"] if prefill else {}
    if prefill:
        origin = "Pre-filled from your message" if prefill["from_chat"] else "Loaded for your choice"
        st.info(f"{origin}: **{context.get('driver', 'no driver')}**, **{context['title']}**. "
                f"Defaults are {context['source']}. Fields marked *default* (grey) were not typed by you.")
    else:
        st.info("Choose a driver and race to load their values, or just type the values below. "
                "All of them are information known before the race starts.")

    # values the user did not supply are written in gray
    st.markdown("<style>input[aria-label*='(default)'] {color: gray; -webkit-text-fill-color: gray}</style>",
                unsafe_allow_html=True)
    version = state.version
    chosen = prefill or {"driver": None, "year": None, "grand_prix": None, "from_chat": False}
    names = assistant.gazetteer.driver_name
    drivers = sorted(assistant.gazetteer.driver_years, key=names.get)
    years = sorted(RACES.year.unique().tolist(), reverse=True)
    held = RACES[RACES.year == chosen["year"]] if chosen["year"] else RACES
    boxes = [("driver", "Driver", drivers, names.get), ("year", "Season", years, str),
             ("grand_prix", "Grand Prix", sorted(held["name"].unique()), str)]
    for column, (key, label, options, show) in zip(st.columns(3), boxes):
        value = chosen[key]
        if chosen["from_chat"]:
            label += " :blue[(from your message)]" if value is not None else ""
        column.selectbox(label, options, index=options.index(value) if value in options else None,
                         format_func=show, placeholder="Not chosen", key=f"{key}_{version}",
                         on_change=boxes_changed, args=(version,))
    st.divider()

    values, columns = {}, st.columns(3)
    for index, (name, (label, kind, low, high, help_text, optional)) in enumerate(FORM.items()):
        with columns[index % 3]:
            default = prefill["values"][name] if prefill else None
            from_user = bool(prefill) and name in prefill["supplied"]
            tag = " :blue[(from your message)]" if from_user else (" :gray[(default)]" if prefill else "")
            unavailable = False
            if optional:
                unavailable = st.checkbox(f"{label}: not available", value=bool(prefill) and default is None,
                                          key=f"na_{name}_{version}",
                                          help="Only if it really does not exist, e.g. a debut or the first race of a season.")
            # a text box, so that missing and out-of-range input is refused instead of silently corrected
            text = st.text_input(label + tag, value="" if default is None else str(default), disabled=unavailable,
                                 key=f"in_{name}_{version}", help=f"{help_text} Allowed: {low} to {high}.",
                                 placeholder=f"{low} to {high}")
            st.caption(f"{'Whole number' if kind == 'int' else 'Decimal'}, {low} to {high}")
            if unavailable:
                values[name] = None
            else:
                try:
                    number = float(text.strip())
                    values[name] = int(number) if kind == "int" and math.isfinite(number) and number == int(number) else number
                except ValueError:
                    values[name] = text.strip()

    if st.button("Predict", type="primary"):
        result = predictor.predict(values)
        if not result["ok"]:
            st.error("No prediction was made:\n\n" + "\n".join(f"- {p}" for p in result["problems"]))
        else:
            edited = bool(prefill) and any(values[k] != prefill["values"][k] for k in FORM)
            facts = predictor.graph_facts(assistant.graph, context)
            reply = predictor.explain(model_id, values, result, context, facts)
            a, b, c = st.columns(3)
            a.metric("Podium probability", f"{result['probability']:.1%}")
            b.metric("Prediction", "PODIUM" if result["podium"] else "NOT PODIUM",
                     help=f"Threshold {result['threshold']:.1%}, chosen in Milestone 1")
            finish = context.get("actual_finish")
            c.metric("Actual finish", f"P{finish}" if finish else "unknown")
            if finish and (edited or prefill["supplied"]):
                st.caption("Note: some values differ from the real ones; the actual finish is for the real race.")

            left, right = st.columns(2)
            with left:
                st.subheader("What the model relied on (SHAP)")
                shap.plots.waterfall(result["shap_explanation"], max_display=10, show=False)
                st.pyplot(plt.gcf(), clear_figure=True)
                with st.expander("LIME view of the same row"):
                    figure = predictor.lime_explanation(values).as_pyplot_figure()
                    st.pyplot(figure)
                    plt.close(figure)
            with right:
                st.subheader("In plain words")
                st.caption(model_id)
                if reply["ok"]:
                    st.markdown(reply["answer"])
                else:
                    st.error(llm.API_ERROR)
                    st.markdown(predictor.fallback_explanation(result))
                st.caption("These are the values the model relies on, not causes of a podium.")
                if facts:
                    with st.expander("Knowledge graph facts used (races before this one)"):
                        st.json(facts)
            log_turn({"message": f"[prediction] {context.get('title', 'manual input')}", "kind": "prediction_result",
                      "intent": "podium_prediction", "entities": {"features": values}, "rows": facts},
                     [{**reply, "prompt": predictor.explanation_messages(values, result, context, facts),
                       "answer": reply["answer"] or predictor.fallback_explanation(result)}])
