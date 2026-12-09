"""Graph retrieval layer (section 2): fixed, parameterised Cypher templates on the Milestone 2 schema.

The language model never writes Cypher and user text is never pasted into a query: only $parameters.
Every template ends with an aggregation or a LIMIT. `graph` (optional) returns the nodes and
relationships behind a non-aggregate answer, so the app can draw them."""
import re

from entities import normalise
from features import MECHANICAL

NAME = "d.forename + ' ' + d.surname"
PERIOD = "r.year >= $year_from AND r.year <= $year_to"
BEFORE = "($before IS NULL OR r.date < date($before))"
THE_RACE = ("r.year = $year AND ($grand_prix IS NULL OR r.name = $grand_prix) "
            "AND ($circuitId IS NULL OR c.circuitId = $circuitId)")
AT_CIRCUIT = "($circuitId IS NULL OR c.circuitId = $circuitId)"
RES = "(d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit)"
TEAM = "(t:Constructor)<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)"
RACE_SCOPE = "Grand Prix races in the knowledge graph (1950-2024)."
POINTS_SCOPE = "Grand Prix results only (1950-2024); sprint points are not included."

TEMPLATES = {}


def add(name, intent, requires, cypher, scope=RACE_SCOPE, graph=None):
    TEMPLATES[name] = {"intent": intent, "requires": requires, "cypher": cypher.strip(),
                       "scope": scope, "graph": graph.strip() if graph else None}


# ---------------------------------------------------------------- driver performance
add("driver_summary", "driver_performance", ["driver"], f"""
MATCH {RES}
WHERE d.driverId = $driverId AND {PERIOD} AND {BEFORE}
RETURN {NAME} AS driver, count(DISTINCT r) AS races, round(sum(res.points), 2) AS points,
       count(DISTINCT CASE WHEN res.position = 1 THEN r END) AS wins,
       count(DISTINCT CASE WHEN res.position <= 3 THEN r END) AS podiums
""", POINTS_SCOPE)
add("driver_podiums_by_season", "driver_performance", ["driver"], f"""
MATCH {RES}
WHERE d.driverId = $driverId AND {PERIOD} AND {BEFORE} AND res.position <= 3
RETURN r.year AS season, count(DISTINCT r) AS podiums,
       count(DISTINCT CASE WHEN res.position = 1 THEN r END) AS wins
ORDER BY season DESC LIMIT 25
""")
add("driver_circuit_record", "driver_performance", ["driver", "circuit_or_gp"], f"""
MATCH {RES}
WHERE d.driverId = $driverId AND {AT_CIRCUIT} AND ($grand_prix IS NULL OR r.name = $grand_prix)
      AND {PERIOD} AND {BEFORE}
RETURN {NAME} AS driver, collect(DISTINCT c.circuit_name) AS circuits, count(DISTINCT r) AS races,
       round(avg(res.positionOrder), 2) AS average_finish, min(res.positionOrder) AS best_finish,
       count(DISTINCT CASE WHEN res.position = 1 THEN r END) AS wins,
       count(DISTINCT CASE WHEN res.position <= 3 THEN r END) AS podiums
""")
add("driver_season_breakdown", "driver_performance", ["driver"], f"""
MATCH {RES}
WHERE d.driverId = $driverId AND {PERIOD}
WITH r.year AS season, count(DISTINCT r) AS races, round(sum(res.points), 2) AS points,
     count(DISTINCT CASE WHEN res.position = 1 THEN r END) AS wins
RETURN season, races, points, wins ORDER BY points DESC, season DESC LIMIT 10
""", POINTS_SCOPE)

# ---------------------------------------------------------------- constructor performance
add("constructor_summary", "constructor_performance", ["constructor"], f"""
MATCH {TEAM}
WHERE t.constructorId = $constructorId AND {PERIOD} AND {BEFORE}
RETURN t.constructor_name AS constructor, count(DISTINCT r) AS races, round(sum(res.points), 2) AS points,
       count(DISTINCT CASE WHEN res.position = 1 THEN r END) AS wins,
       sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podium_finishes
""", POINTS_SCOPE)
add("constructor_reliability", "constructor_performance", ["constructor"], f"""
MATCH {TEAM}, (res)-[:HAS_STATUS]->(s:Status)
WHERE t.constructorId = $constructorId AND {PERIOD} AND {BEFORE}
WITH t, count(res) AS entries,
     sum(CASE WHEN s.status = 'Finished' OR s.status STARTS WITH '+' THEN 1 ELSE 0 END) AS classified
RETURN t.constructor_name AS constructor, entries, classified,
       round(toFloat(classified) / entries, 3) AS reliability
LIMIT 1
""", "Reliability = entries with status Finished or '+N Laps' divided by all entries.")
add("constructor_drivers", "constructor_performance", ["constructor"], f"""
MATCH {TEAM}, (res)-[:BY_DRIVER]->(d:Driver)
WHERE t.constructorId = $constructorId AND {PERIOD}
WITH {NAME} AS driver, count(DISTINCT r) AS races, round(sum(res.points), 2) AS points
RETURN driver, races, points ORDER BY points DESC, driver LIMIT 10
""", POINTS_SCOPE)
add("constructor_by_season", "constructor_performance", ["constructor"], f"""
MATCH {TEAM}
WHERE t.constructorId = $constructorId AND {PERIOD}
WITH r.year AS season, round(sum(res.points), 2) AS points,
     count(DISTINCT CASE WHEN res.position = 1 THEN r END) AS wins
RETURN season, points, wins ORDER BY points DESC, season DESC LIMIT 10
""", POINTS_SCOPE)

# ---------------------------------------------------------------- head to head
PAIR = ("(a:Driver {driverId: $driverId})<-[:BY_DRIVER]-(x:%s)-[:FOR_RACE]->(r:Race)"
        "<-[:FOR_RACE]-(y:%s)-[:BY_DRIVER]->(b:Driver {driverId: $driverId2}),\n"
        "      (x)-[:FOR_CONSTRUCTOR]->(t:Constructor)<-[:FOR_CONSTRUCTOR]-(y)")
SHARED = PERIOD + " AND ($constructorId IS NULL OR t.constructorId = $constructorId)"
H2H = f"MATCH {PAIR % ('Result', 'Result')}\nWHERE {SHARED}"
A, B = "a.forename + ' ' + a.surname", "b.forename + ' ' + b.surname"
TEAMMATE_SCOPE = "Only races where both drivers drove for the same constructor."
add("h2h_finish", "head_to_head", ["two_drivers"], H2H + f"""
RETURN t.constructor_name AS constructor, {A} AS driver_a, {B} AS driver_b, count(DISTINCT r) AS shared_races,
       count(DISTINCT CASE WHEN x.positionOrder < y.positionOrder THEN r END) AS driver_a_ahead,
       count(DISTINCT CASE WHEN y.positionOrder < x.positionOrder THEN r END) AS driver_b_ahead
ORDER BY shared_races DESC LIMIT 5
""", TEAMMATE_SCOPE + " 'Ahead' compares finishing order.")
add("h2h_points", "head_to_head", ["two_drivers"], H2H + f"""
RETURN t.constructor_name AS constructor, {A} AS driver_a, {B} AS driver_b, count(DISTINCT r) AS shared_races,
       round(sum(x.points), 2) AS driver_a_points, round(sum(y.points), 2) AS driver_b_points
ORDER BY shared_races DESC LIMIT 5
""", TEAMMATE_SCOPE + " Sprint points are not included.")
add("h2h_podiums", "head_to_head", ["two_drivers"], H2H + f"""
RETURN {A} AS driver_a, {B} AS driver_b, count(DISTINCT r) AS shared_races,
       count(DISTINCT CASE WHEN x.position = 1 THEN r END) AS driver_a_wins,
       count(DISTINCT CASE WHEN y.position = 1 THEN r END) AS driver_b_wins,
       count(DISTINCT CASE WHEN x.position <= 3 THEN r END) AS driver_a_podiums,
       count(DISTINCT CASE WHEN y.position <= 3 THEN r END) AS driver_b_podiums
ORDER BY shared_races DESC LIMIT 1
""", TEAMMATE_SCOPE)
add("h2h_qualifying", "head_to_head", ["two_drivers"], f"""
MATCH {PAIR % ('Qualifying', 'Qualifying')}
WHERE {SHARED}
RETURN {A} AS driver_a, {B} AS driver_b, count(DISTINCT r) AS shared_qualifyings,
       count(DISTINCT CASE WHEN x.position < y.position THEN r END) AS driver_a_ahead,
       count(DISTINCT CASE WHEN y.position < x.position THEN r END) AS driver_b_ahead
ORDER BY shared_qualifyings DESC LIMIT 1
""", TEAMMATE_SCOPE + " Uses qualifying records, which are complete only from 2003.")

# ---------------------------------------------------------------- race and circuit facts
RACE_PATH = "(d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit)"
RACE_GRAPH = (f"MATCH p = {RACE_PATH}, q = (res)-[:FOR_CONSTRUCTOR]->(:Constructor)\n"
              f"WHERE {THE_RACE} AND res.positionOrder <= %d RETURN p, q ORDER BY res.positionOrder LIMIT %d")
add("race_podium", "race_circuit_facts", ["race"], f"""
MATCH {RES}, (res)-[:FOR_CONSTRUCTOR]->(t:Constructor)
WHERE {THE_RACE} AND res.position <= 3
RETURN r.year AS season, r.name AS race, res.position AS position, {NAME} AS driver,
       t.constructor_name AS constructor, res.grid AS grid
ORDER BY season, position, driver LIMIT 8
""", graph=RACE_GRAPH % (3, 8))
add("race_results", "race_circuit_facts", ["race"], f"""
MATCH {RES}, (res)-[:FOR_CONSTRUCTOR]->(t:Constructor), (res)-[:HAS_STATUS]->(s:Status)
WHERE {THE_RACE}
RETURN r.name AS race, res.positionOrder AS finishing_order, {NAME} AS driver, t.constructor_name AS constructor,
       res.grid AS grid, s.status AS status
ORDER BY finishing_order LIMIT 10
""", RACE_SCOPE + " Only the first 10 finishers are listed.", graph=RACE_GRAPH % (10, 10))
add("circuit_info", "race_circuit_facts", ["circuit"], """
MATCH (c:Circuit {circuitId: $circuitId})
OPTIONAL MATCH (r:Race)-[:AT_CIRCUIT]->(c)
RETURN c.circuit_name AS circuit, c.circuit_loc AS location, c.circuit_country AS country,
       count(r) AS races_held, min(r.year) AS first_season, max(r.year) AS last_season
""", graph="MATCH p = (r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId}) RETURN p ORDER BY r.date DESC LIMIT 6")
add("circuit_races", "race_circuit_facts", ["circuit"], f"""
MATCH (r:Race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE c.circuitId = $circuitId AND {PERIOD}
RETURN r.year AS season, r.name AS race, toString(r.date) AS date
ORDER BY r.date DESC LIMIT 15
""", RACE_SCOPE + " At most the 15 most recent races are listed.", graph=f"MATCH p = (r:Race)-[:AT_CIRCUIT]->(c:Circuit {{circuitId: $circuitId}}) WHERE {PERIOD} RETURN p ORDER BY r.date DESC LIMIT 15")
add("circuit_most_wins", "race_circuit_facts", ["circuit"], f"""
MATCH {RES}
WHERE c.circuitId = $circuitId AND {PERIOD} AND res.position = 1
WITH {NAME} AS driver, count(DISTINCT r) AS wins
RETURN driver, wins ORDER BY wins DESC, driver LIMIT 5
""")

# ---------------------------------------------------------------- qualifying and grid
add("pole_at_race", "qualifying_grid", ["race"], f"""
MATCH {RES}
WHERE {THE_RACE} AND res.grid = 1
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(qu:Qualifying)-[:FOR_RACE]->(r)
RETURN r.year AS season, r.name AS race, {NAME} AS driver_on_pole_slot, res.positionOrder AS finished,
       qu.position AS qualifying_position
ORDER BY season LIMIT 5
""", "Pole is taken as grid slot 1 (the actual starting order, after penalties).",
    graph=f"MATCH p = {RACE_PATH} WHERE {THE_RACE} AND res.grid = 1 RETURN p LIMIT 5")
add("pole_count", "qualifying_grid", [], f"""
MATCH {RES}
WHERE res.grid = 1 AND {PERIOD} AND {AT_CIRCUIT} AND ($driverId IS NULL OR d.driverId = $driverId)
WITH {NAME} AS driver, count(DISTINCT r) AS pole_starts
RETURN driver, pole_starts ORDER BY pole_starts DESC, driver LIMIT 5
""", "Pole is counted as starting from grid slot 1.")
add("grid_gains", "qualifying_grid", ["year_or_circuit"], f"""
MATCH {RES}
WHERE {PERIOD} AND {AT_CIRCUIT} AND ($grand_prix IS NULL OR r.name = $grand_prix)
      AND res.grid > 0 AND res.position IS NOT NULL
RETURN {NAME} AS driver, r.year AS season, r.name AS race, res.grid AS grid, res.position AS finish,
       res.grid - res.position AS places_gained
ORDER BY places_gained DESC, finish, driver LIMIT 5
""", "Classified finishers only; pit-lane starts are left out.",
    graph=f"MATCH p = {RES} WHERE {PERIOD} AND {AT_CIRCUIT} AND ($grand_prix IS NULL OR r.name = $grand_prix) "
          "AND res.grid > 0 AND res.position IS NOT NULL "
          "RETURN p ORDER BY res.grid - res.position DESC, res.position LIMIT 5")
add("q3_appearances", "qualifying_grid", [], f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(qu:Qualifying)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE qu.q3 IS NOT NULL AND {PERIOD} AND {AT_CIRCUIT} AND ($driverId IS NULL OR d.driverId = $driverId)
WITH {NAME} AS driver, count(DISTINCT r) AS q3_appearances
RETURN driver, q3_appearances ORDER BY q3_appearances DESC, driver LIMIT 5
""", "Q3 times exist from 2006 in the data.")
add("grid_and_finish", "qualifying_grid", ["driver", "race"], f"""
MATCH {RES}
WHERE d.driverId = $driverId AND {THE_RACE}
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(qu:Qualifying)-[:FOR_RACE]->(r)
RETURN r.year AS season, r.name AS race, {NAME} AS driver, qu.position AS qualifying_position,
       qu.q1 AS q1, qu.q2 AS q2, qu.q3 AS q3, res.grid AS grid, res.positionOrder AS finishing_order
ORDER BY season LIMIT 5
""", "Grid 0 means a pit-lane start.",
    graph=f"MATCH p = {RACE_PATH} WHERE d.driverId = $driverId AND {THE_RACE} RETURN p LIMIT 4")

# ---------------------------------------------------------------- pit stops
STOPS = "(d:Driver)<-[:BY_DRIVER]-(ps:PitStop)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit)"
PIT_SCOPE = "Pit stop data starts in 2011. Durations are the recorded pit lane times, not only the stationary time."
PIT_GRAPH = (f"MATCH p = {STOPS} WHERE {THE_RACE} AND ($driverId IS NULL OR d.driverId = $driverId) "
             "RETURN p ORDER BY ps.milliseconds LIMIT %d")
add("fastest_pit_stops", "pit_stops", ["race"], f"""
MATCH {STOPS}
WHERE {THE_RACE}
RETURN r.name AS race, {NAME} AS driver, ps.lap AS lap, ps.stop AS stop_number, ps.duration AS duration_seconds
ORDER BY ps.milliseconds, driver LIMIT 5
""", PIT_SCOPE, graph=PIT_GRAPH % 5)
add("driver_pit_stops", "pit_stops", ["driver", "race"], f"""
MATCH {STOPS}
WHERE d.driverId = $driverId AND {THE_RACE}
RETURN r.name AS race, {NAME} AS driver, ps.stop AS stop_number, ps.lap AS lap, ps.duration AS duration_seconds
ORDER BY stop_number LIMIT 10
""", PIT_SCOPE, graph=PIT_GRAPH % 10)
add("average_stops", "pit_stops", ["year_or_circuit"], f"""
MATCH {STOPS}
WHERE {PERIOD} AND {AT_CIRCUIT} AND ($grand_prix IS NULL OR r.name = $grand_prix)
      AND ($driverId IS NULL OR d.driverId = $driverId)
WITH r, d, count(ps) AS stops
RETURN count(DISTINCT r) AS races, count(*) AS driver_race_entries_with_stops, sum(stops) AS total_stops,
       round(avg(stops), 2) AS average_stops_per_driver
""", PIT_SCOPE + " The average covers drivers who made at least one stop.")
add("most_stops", "pit_stops", ["race"], f"""
MATCH {STOPS}
WHERE {THE_RACE}
WITH {NAME} AS driver, count(ps) AS stops
RETURN driver, stops ORDER BY stops DESC, driver LIMIT 5
""", PIT_SCOPE)

# ---------------------------------------------------------------- season and history
add("driver_points_leaders", "season_history", ["period"], f"""
MATCH {RES}
WHERE {PERIOD}
WITH {NAME} AS driver, round(sum(res.points), 2) AS points,
     count(DISTINCT CASE WHEN res.position = 1 THEN r END) AS wins
RETURN driver, points, wins ORDER BY points DESC, wins DESC, driver LIMIT 5
""", POINTS_SCOPE + " This is a sum of race points, not the official championship table.")
add("constructor_points_leaders", "season_history", ["period"], f"""
MATCH {TEAM}
WHERE {PERIOD}
WITH t.constructor_name AS constructor, round(sum(res.points), 2) AS points,
     count(DISTINCT CASE WHEN res.position = 1 THEN r END) AS wins
RETURN constructor, points, wins ORDER BY points DESC, wins DESC, constructor LIMIT 5
""", POINTS_SCOPE + " This is a sum of race points, not the official championship table.")
add("season_counts", "season_history", ["period"], f"""
MATCH {RES}, (res)-[:FOR_CONSTRUCTOR]->(t:Constructor)
WHERE {PERIOD}
RETURN count(DISTINCT d) AS drivers, count(DISTINCT t) AS constructors, count(DISTINCT r) AS races
""", "Counts everyone who has a result entry in the period.")
add("team_changes", "season_history", ["two_years"], f"""
MATCH {RES}, (res)-[:FOR_CONSTRUCTOR]->(t:Constructor)
WHERE r.year IN [$year_from, $year_to]
WITH d, r.year AS yr, t, count(res) AS entries
ORDER BY entries DESC, t.constructorId
WITH d, yr, head(collect(t)) AS main
WITH d, collect(CASE WHEN yr = $year_from THEN main END)[0] AS earlier,
        collect(CASE WHEN yr = $year_to THEN main END)[0] AS later
WHERE earlier IS NOT NULL AND later IS NOT NULL AND earlier <> later
RETURN {NAME} AS driver, earlier.constructor_name AS from_team, later.constructor_name AS to_team
ORDER BY driver LIMIT 30
""", "Main team = the constructor with most race entries that season; only drivers who raced in both seasons. At most 30 drivers are listed.")
add("season_calendar", "season_history", ["year"], """
MATCH (r:Race)-[:IN_SEASON]->(s:Season {year: $year}), (r)-[:AT_CIRCUIT]->(c:Circuit)
RETURN r.round AS round, r.name AS race, c.circuit_name AS circuit, toString(r.date) AS date
ORDER BY round LIMIT 30
""", graph="MATCH p = (c:Circuit)<-[:AT_CIRCUIT]-(r:Race)-[:IN_SEASON]->(s:Season {year: $year}) RETURN p ORDER BY r.round LIMIT 30")

# ---------------------------------------------------------------- data insights (our own intent)
add("front_row_conversion", "data_insights", [], f"""
MATCH (res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE res.grid IN [1, 2] AND {PERIOD} AND {AT_CIRCUIT}
WITH c.circuit_name AS circuit, count(res) AS front_row_starts,
     sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums
WHERE front_row_starts >= 10 OR $circuitId IS NOT NULL
RETURN circuit, front_row_starts, podiums, round(toFloat(podiums) / front_row_starts, 3) AS conversion
ORDER BY conversion DESC, front_row_starts DESC LIMIT 5
""", "Front row = grid slots 1 and 2. Circuits with fewer than 10 front-row starts are left out of the ranking.")
add("home_record", "data_insights", ["driver"], f"""
MATCH {RES}
WHERE d.driverId = $driverId AND {PERIOD} AND res.grid > 0
WITH r, res, c.circuit_country IN coalesce($home_map[d.nationality], []) AS home
RETURN CASE WHEN home THEN 'home' ELSE 'away' END AS venue, count(DISTINCT r) AS races,
       count(DISTINCT CASE WHEN res.position <= 3 THEN r END) AS podiums,
       round(toFloat(count(DISTINCT CASE WHEN res.position <= 3 THEN r END)) / count(DISTINCT r), 3) AS podium_rate,
       round(avg(res.grid), 2) AS average_grid
ORDER BY venue DESC LIMIT 2
""", "Raw rates, not corrected for starting position.")
add("mechanical_retirements", "data_insights", [], f"""
MATCH {TEAM}, (res)-[:HAS_STATUS]->(s:Status)
WHERE {PERIOD} AND ($constructorId IS NULL OR t.constructorId = $constructorId)
WITH t.constructor_name AS constructor, count(res) AS entries,
     sum(CASE WHEN s.status IN $mechanical THEN 1 ELSE 0 END) AS mechanical_retirements
WHERE entries >= 40 OR $constructorId IS NOT NULL
RETURN constructor, entries, mechanical_retirements,
       round(toFloat(mechanical_retirements) / entries, 3) AS rate
ORDER BY rate DESC, constructor LIMIT 5
""", "Per race entry. Mechanical = the Milestone 1 list of car-failure statuses. Teams with under 40 entries are left out of the ranking.")
add("mechanical_retirement_counts", "data_insights", [], f"""
MATCH {TEAM}, (res)-[:HAS_STATUS]->(s:Status)
WHERE {PERIOD} AND ($constructorId IS NULL OR t.constructorId = $constructorId) AND s.status IN $mechanical
WITH t.constructor_name AS constructor, count(res) AS mechanical_retirements
RETURN constructor, mechanical_retirements ORDER BY mechanical_retirements DESC, constructor LIMIT 5
""", "Counts race entries. Mechanical = the Milestone 1 list of car-failure statuses. Teams with more entries have more chances to retire.")
add("retirement_reasons", "data_insights", [], f"""
MATCH (res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit), (res)-[:HAS_STATUS]->(s:Status)
WHERE {PERIOD} AND {AT_CIRCUIT} AND s.status <> 'Finished' AND NOT s.status STARTS WITH '+'
WITH s.status AS reason, count(res) AS entries
RETURN reason, entries ORDER BY entries DESC, reason LIMIT 8
""", "Counts every entry whose status is not Finished or '+N Laps', including non-qualifiers.")
add("pole_to_win", "data_insights", [], f"""
MATCH (res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE res.grid = 1 AND {PERIOD} AND {AT_CIRCUIT}
RETURN count(res) AS pole_starts, sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins_from_pole,
       round(toFloat(sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END)) / count(res), 3) AS share_won
""", "Pole = grid slot 1.")

HOME_COUNTRIES = {  # driver nationality -> circuit countries counted as home
    "British": ["UK"], "German": ["Germany"], "Italian": ["Italy", "San Marino"], "French": ["France"],
    "Spanish": ["Spain"], "Dutch": ["Netherlands"], "Belgian": ["Belgium"], "Austrian": ["Austria"],
    "Brazilian": ["Brazil"], "American": ["USA", "United States"], "Australian": ["Australia"],
    "Canadian": ["Canada"], "Mexican": ["Mexico"], "Japanese": ["Japan"], "Monegasque": ["Monaco"],
    "Swiss": ["Switzerland"], "Argentine": ["Argentina"], "Argentinian": ["Argentina"], "Swedish": ["Sweden"],
    "South African": ["South Africa"], "Portuguese": ["Portugal"], "Hungarian": ["Hungary"],
    "Chinese": ["China"], "Russian": ["Russia"], "Indian": ["India"], "Malaysian": ["Malaysia"],
}


# ---------------------------------------------------------------- which template?
def choose_template(intent, message, entities):
    """Deterministic choice of one template inside an intent, from keywords and the entities present."""
    text = normalise(message)
    has = lambda pattern: bool(re.search(pattern, text))
    driver, circuit = entities.get("drivers"), entities.get("circuit")
    place = bool(circuit or entities.get("grand_prix"))
    one_race = bool(entities.get("year") and place)
    by_season = r"\bbest season\b|\bseason by season\b|\bper season\b|\beach season\b|\bby season\b"

    if intent == "driver_performance":
        if place:
            return "driver_circuit_record"
        if has(r"\bpodiums? (by|per|in each) season\b|\bwhich (seasons|years)\b"):
            return "driver_podiums_by_season"
        if has(by_season):
            return "driver_season_breakdown"
        return "driver_summary"
    if intent == "constructor_performance":
        if has(r"\breliab|\bdependab|\bfinishing rate\b|\bfinish(ed)? the race\b|\bmake it\b|\bto the flag\b"):
            return "constructor_reliability"
        if has(r"\bdrivers?\b|\bwho\b"):
            return "constructor_drivers"
        if has(by_season):
            return "constructor_by_season"
        return "constructor_summary"
    if intent == "head_to_head":
        if has(r"\bqualif"):
            return "h2h_qualifying"
        if has(r"\bpoints\b|\bscored\b"):
            return "h2h_points"
        if has(r"\bwins?\b|\bpodiums?\b|\bwon\b"):
            return "h2h_podiums"
        return "h2h_finish"
    if intent == "race_circuit_facts":
        if circuit and has(r"\bmost wins\b|\bmost successful\b|\bwon the most\b|\bmost victories\b"):
            return "circuit_most_wins"
        if circuit and has(r"\bwhere\b|\blocat|\bcountry\b|\bcity\b|\bhow (many|often)\b|\bfirst race\b"):
            return "circuit_info"
        if circuit and not entities.get("year") and has(r"\bheld\b|\blist\b|\braces\b|\bwhich years\b|\bwhen\b"):
            return "circuit_races"
        if has(r"\bfull results?\b|\btop (10|ten|5|five)\b|\bclassification\b|\bresults\b"):
            return "race_results"
        if circuit and not entities.get("year") and not entities.get("grand_prix"):
            return "circuit_info"
        return "race_podium"
    if intent == "qualifying_grid":
        if has(r"\b(gain|gained|gains|made up|moved up|climbed|recover\w*)\b"):
            return "grid_gains"
        if has(r"\bq3\b|\bfinal qualifying\b"):
            return "q3_appearances"
        if driver and place and not has(r"\bhow many\b"):
            return "grid_and_finish"
        if one_race:
            return "pole_at_race"
        return "pole_count"
    if intent == "pit_stops":
        if has(r"\baverage\b|\btypical\b") and not has(r"\bduration\b|\btime\b"):
            return "average_stops"
        if driver:
            return "driver_pit_stops"
        if has(r"\bmost\b"):
            return "most_stops"
        return "fastest_pit_stops"
    if intent == "season_history":
        if has(r"\bchang|\bswitch|\bmoved\b|\bdifferent (team|constructor)\b"):
            return "team_changes"
        if has(r"\bcalendar\b|\blist\b|\bschedule\b|\bwhich races\b"):
            return "season_calendar"
        if has(r"\bhow many\b|\bnumber of\b|\bsize of\b|\bcount\b"):
            return "season_counts"
        if has(r"\bconstructors?\b|\bteams?\b"):
            return "constructor_points_leaders"
        return "driver_points_leaders"
    if intent == "data_insights":
        if has(r"\bhome\b"):
            return "home_record"
        if has(r"\bfront row\b"):
            return "front_row_conversion"
        if has(r"\bpole\b"):
            return "pole_to_win"
        if has(r"\breasons?\b|\bwhy\b|\bcommon\b|\bengine|\bgearbox|\bcauses?\b|\bdrop(ped)? out\b"):
            return "retirement_reasons"
        if has(r"\bmechanical\b|\bfail|\bbroke|\bbreak|\bretire|\bdnf\b"):
            if has(r"\bmost\b|\bhow many\b|\bnumber of\b") and not has(r"\brate\b|\bshare\b|\bpercent|\boften\b|\breliab"):
                return "mechanical_retirement_counts"  # "most retirements" asks for a count, not a rate
            return "mechanical_retirements"
        return "front_row_conversion"
    return None


def missing_entities(name, entities):
    """Return a clarifying question if the template lacks something, else None."""
    e = entities
    place = e.get("circuit") or e.get("grand_prix")
    checks = {
        "driver": (bool(e.get("drivers")), "Which driver do you mean?"),
        "two_drivers": (len(e.get("drivers", [])) >= 2, "Which two drivers should I compare?"),
        "constructor": (bool(e.get("constructors")), "Which constructor (team) do you mean?"),
        "circuit": (bool(e.get("circuit")), "Which circuit do you mean? You can give its name or city."),
        "circuit_or_gp": (bool(place), "Which circuit or Grand Prix do you mean?"),
        "race": (bool(e.get("year") and place),
                 "Which race do you mean? Please give the Grand Prix (or circuit) and the year."),
        "year": (bool(e.get("year")), "Which season do you mean?"),
        "period": (any(e.get(k) for k in ("year", "year_from", "year_to")), "Which season or years do you mean?"),
        "two_years": (bool(e.get("year_from") and e.get("year_to")),
                      "Between which two seasons? For example 2020 and 2021."),
        "year_or_circuit": (bool(place) or any(e.get(k) for k in ("year", "year_from", "year_to")),
                            "For which season, circuit or race?"),
    }
    for requirement in TEMPLATES[name]["requires"]:
        ok, question = checks[requirement]
        if not ok:
            return question
    return None


def parameters(entities, before=None):
    """All values a template can use, as query parameters."""
    drivers = entities.get("drivers", [])
    year = entities.get("year")
    return {
        "driverId": drivers[0] if drivers else None,
        "driverId2": drivers[1] if len(drivers) > 1 else None,
        "constructorId": entities["constructors"][0] if entities.get("constructors") else None,
        "circuitId": entities.get("circuit"),
        "grand_prix": entities.get("grand_prix"),
        "year": year,
        "year_from": year or entities.get("year_from") or 1950,
        "year_to": year or entities.get("year_to") or 2100,
        "before": before,
        "home_map": HOME_COUNTRIES,
        "mechanical": sorted(MECHANICAL),
    }
