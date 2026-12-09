"""Checks that need the running graph (no language model calls):
1. every Cypher template runs and returns rows for a sample question;
2. the follow-up and clarification behaviour of section 1.b."""
from graph import KnowledgeGraph
from pipeline import Assistant, new_session
from templates import TEMPLATES, parameters

graph = KnowledgeGraph()
assistant = Assistant(graph=graph)
gaz = assistant.gazetteer

SAMPLES = {
    "driver_summary": "Lewis Hamilton 2019", "driver_podiums_by_season": "Fernando Alonso",
    "driver_circuit_record": "Lewis Hamilton Silverstone before 2020", "driver_season_breakdown": "Sebastian Vettel",
    "constructor_summary": "Ferrari 2018", "constructor_reliability": "Williams 2014 to 2021",
    "constructor_drivers": "McLaren 2007", "constructor_by_season": "Williams",
    "h2h_finish": "Lando Norris Daniel Ricciardo McLaren", "h2h_points": "Lewis Hamilton George Russell",
    "h2h_podiums": "Lewis Hamilton Valtteri Bottas", "h2h_qualifying": "Charles Leclerc Carlos Sainz",
    "race_podium": "2019 German Grand Prix", "race_results": "2021 Abu Dhabi Grand Prix",
    "circuit_info": "Monza", "circuit_races": "Zandvoort", "circuit_most_wins": "Silverstone",
    "pole_at_race": "2021 French Grand Prix", "pole_count": "2016", "grid_gains": "Monza 2021",
    "q3_appearances": "Lando Norris 2022", "grid_and_finish": "Max Verstappen 2022 Belgian Grand Prix",
    "fastest_pit_stops": "2023 Qatar Grand Prix", "driver_pit_stops": "Max Verstappen 2021 Dutch Grand Prix",
    "average_stops": "Monaco 2019", "most_stops": "2021 Hungarian Grand Prix",
    "driver_points_leaders": "2010", "constructor_points_leaders": "1998", "season_counts": "1989",
    "team_changes": "2020 and 2021", "season_calendar": "2024", "front_row_conversion": "2014 to 2024",
    "home_record": "Lewis Hamilton", "mechanical_retirements": "2014 to 2021", "mechanical_retirement_counts": "2014 to 2021", "retirement_reasons": "Monaco",
    "pole_to_win": "Monaco",
}

print("== templates")
failed = 0
for name in TEMPLATES:
    entities, ambiguous = gaz.extract(SAMPLES[name])
    try:
        rows, _, subgraph = graph.run(name, parameters(entities))
        graph_note = f"  subgraph {len(subgraph['nodes'])} nodes/{len(subgraph['edges'])} edges" if subgraph else ""
        ok = bool(rows) and not ambiguous and (subgraph is None or subgraph["edges"])
        failed += not ok
        print(f"{'OK ' if ok else 'BAD'} {name:28} {len(rows):>3} rows{graph_note}  first: {str(rows[0])[:110] if rows else '-'}")
    except Exception as error:
        failed += 1
        print(f"ERR {name:28} {type(error).__name__}: {str(error)[:200]}")
print(f"{len(TEMPLATES) - failed}/{len(TEMPLATES)} templates fine")

print("\n== conversations")
CONVERSATIONS = [
    ["How many points did Lewis Hamilton score in 2019?", "And in 2020?", "What about Norris?", "2021?",
     "What is the weather in Cairo today?", "How many wins did he have in 2022?"],
    ["How many points did Schumacher score in 2004?", "Michael"],
    ["Who won the German Grand Prix?", "2019"],
    ["Who finished ahead more often, Norris or Ricciardo at McLaren?"],
    ["Who won the 2020 German Grand Prix?"],
    ["How many wins did Hamilton have at Silverstone before 2020?", "Lewis"],
    ["Which drivers changed teams between 2020 and 2021?"],
    ["Predict Norris at the 2024 Miami Grand Prix"],
    ["How reliable was Williams between 2014 and 2021?", "what about Ferrari?"],
]
for conversation in CONVERSATIONS:
    session = new_session()
    print()
    for message in conversation:
        turn = assistant.handle(message, session)
        extra = str(turn["rows"][:2])[:170] if turn.get("rows") else turn.get("text", "")
        print(f"  > {message}\n    [{turn['kind']}] {turn.get('intent')}/{turn.get('template')} "
              f"{gaz.describe(turn.get('entities') or {})}\n    {extra}")
