"""
Create_kg.py  --  Milestone 2: Formula 1 Knowledge Graph in Neo4j

Reads the nine CSV files located in the same directory as this script and
builds the Knowledge Graph defined in the Milestone 2 description.

  Entity nodes : Driver, Constructor, Circuit, Season, Status, Race
  Fact nodes   : Result, Qualifying, PitStop

Design notes
------------
* Credentials are read from config.txt (same directory) by KEY, not by line
  number: URI, USERNAME, PASSWORD and (optionally) DATABASE.  No database name
  is hardcoded; if DATABASE is absent the server default is used.
* Idempotent: unique constraints are created IF NOT EXISTS, and every node and
  relationship is written with MERGE, so re-running the script never creates
  duplicates (node properties are simply overwritten with the same values).
* Parents first: Driver, Constructor, Circuit, Season, Status, Race are loaded
  (in that order) before Result, Qualifying and PitStop, and relationships are
  created only after both endpoints exist.
* Missing values (the literal \\N, or an empty cell such as q2/q3 in
  qualifying.csv) are never stored: the property is omitted instead.
* Property types: identifiers (except PitStop.eventId) and all whole-number
  values are integers; points, lat, lng and fastestLapSpeed are floats;
  Driver.dob and Race.date are Neo4j dates; everything else is a string.
"""

import csv
import sys
from datetime import date
from pathlib import Path

from neo4j import GraphDatabase

BATCH_SIZE = 2000
SCRIPT_DIR = Path(__file__).resolve().parent

# Expected size of the finished graph (from the milestone description).
EXPECTED_NODES = 51_113
EXPECTED_RELATIONSHIPS = 163_510


# --------------------------------------------------------------------------- #
# Configuration / file helpers
# --------------------------------------------------------------------------- #
def find_file(name):
    """Return the path of `name`, looking next to the script first, then in cwd."""
    for folder in (SCRIPT_DIR, Path.cwd()):
        candidate = folder / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Required file '{name}' was not found next to the script.")


def read_config(name="config.txt"):
    """Parse KEY=VALUE lines of config.txt. Values are read by key, never by position."""
    config = {}
    with open(find_file(name), encoding="utf-8-sig") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()
    for required in ("URI", "USERNAME", "PASSWORD"):
        if required not in config:
            raise KeyError(f"config.txt is missing the required key '{required}'")
    return config


def read_csv(name):
    with open(find_file(name), newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------- #
# Value conversion (missing values -> None, so the caller can omit the property)
# --------------------------------------------------------------------------- #
def is_missing(value):
    return value is None or value.strip() in ("", "\\N")


def to_str(value):
    return None if is_missing(value) else value.strip()


def to_int(value):
    if is_missing(value):
        return None
    return int(float(value))  # tolerates "10" as well as "10.0"


def to_float(value):
    return None if is_missing(value) else float(value)


def to_date(value):
    return None if is_missing(value) else date.fromisoformat(value.strip())


def props(**kwargs):
    """Drop every property whose value is missing (None)."""
    return {k: v for k, v in kwargs.items() if v is not None}


# --------------------------------------------------------------------------- #
# Row builders: one function per CSV, returning rows for UNWIND
#   {"id": <unique id>, "props": {<all properties, missing ones omitted>}}
# --------------------------------------------------------------------------- #
def driver_rows():
    return [
        {"id": to_int(r["driverId"]), "props": props(
            driverId=to_int(r["driverId"]),
            driverRef=to_str(r["driverRef"]),
            number=to_int(r["number"]),
            code=to_str(r["code"]),
            forename=to_str(r["forename"]),
            surname=to_str(r["surname"]),
            dob=to_date(r["dob"]),
            nationality=to_str(r["nationality"]),
        )}
        for r in read_csv("drivers.csv")
    ]


def constructor_rows():
    return [
        {"id": to_int(r["constructorId"]), "props": props(
            constructorId=to_int(r["constructorId"]),
            constructorRef=to_str(r["constructorRef"]),
            constructor_name=to_str(r["name"]),
            constructor_nationality=to_str(r["nationality"]),
        )}
        for r in read_csv("constructors.csv")
    ]


def circuit_rows():
    return [
        {"id": to_int(r["circuitId"]), "props": props(
            circuitId=to_int(r["circuitId"]),
            circuitRef=to_str(r["circuitRef"]),
            circuit_name=to_str(r["name"]),
            circuit_loc=to_str(r["location"]),
            circuit_country=to_str(r["country"]),
            lat=to_float(r["lat"]),
            lng=to_float(r["lng"]),
            alt=to_int(r["alt"]),
        )}
        for r in read_csv("circuits.csv")
    ]


def season_rows():
    return [
        {"id": to_int(r["year"]), "props": props(year=to_int(r["year"]))}
        for r in read_csv("seasons.csv")
    ]


def status_rows():
    return [
        {"id": to_int(r["statusId"]), "props": props(
            statusId=to_int(r["statusId"]),
            status=to_str(r["status"]),
        )}
        for r in read_csv("status.csv")
    ]


def race_rows():
    return [
        {"id": to_int(r["raceId"]), "props": props(
            raceId=to_int(r["raceId"]),
            year=to_int(r["year"]),
            round=to_int(r["round"]),
            name=to_str(r["name"]),
            date=to_date(r["date"]),
            time=to_str(r["time"]),
        )}
        for r in read_csv("races.csv")
    ]


def result_rows():
    return [
        {"id": to_int(r["resultId"]), "props": props(
            resultId=to_int(r["resultId"]),
            number=to_int(r["number"]),
            grid=to_int(r["grid"]),
            position=to_int(r["position"]),
            positionText=to_str(r["positionText"]),
            positionOrder=to_int(r["positionOrder"]),
            points=to_float(r["points"]),
            laps=to_int(r["laps"]),
            time=to_str(r["time"]),
            milliseconds=to_int(r["milliseconds"]),
            fastestLap=to_int(r["fastestLap"]),
            rank=to_int(r["rank"]),
            fastestLapTime=to_str(r["fastestLapTime"]),
            fastestLapSpeed=to_float(r["fastestLapSpeed"]),
        )} for r in read_csv("results.csv")
    ]


def qualifying_rows():
    return [
        {"id": to_int(r["qualifyId"]), "props": props(
            qualifyId=to_int(r["qualifyId"]),
            number=to_int(r["number"]),
            position=to_int(r["position"]),
            q1=to_str(r["q1"]),
            q2=to_str(r["q2"]),
            q3=to_str(r["q3"]),
        )}
        for r in read_csv("qualifying.csv")
    ]


def pitstop_rows():
    rows = []
    for r in read_csv("pit_stops.csv"):
        # eventId is the only identifier that is NOT an integer: raceId:driverId:stop
        event_id = f"{int(r['raceId'])}:{int(r['driverId'])}:{int(r['stop'])}"
        rows.append({"id": event_id, "props": props(
            eventId=event_id,
            stop=to_int(r["stop"]),
            lap=to_int(r["lap"]),
            time=to_str(r["time"]),
            duration=to_str(r["duration"]),
            milliseconds=to_int(r["milliseconds"]),
        )})
    return rows


def link_rows(csv_name, id_col, target_col, id_is_event=False):
    """Rows {a: <fact id>, b: <parent id>} for one relationship type."""
    rows = []
    for r in read_csv(csv_name):
        if id_is_event:
            a = f"{int(r['raceId'])}:{int(r['driverId'])}:{int(r['stop'])}"
        else:
            a = to_int(r[id_col])
        b = to_int(r[target_col])
        if a is not None and b is not None:
            rows.append({"a": a, "b": b})
    return rows


# --------------------------------------------------------------------------- #
# Neo4j writers
# --------------------------------------------------------------------------- #
# (label, unique-identifier property, constraint name)
CONSTRAINTS = [
    ("Driver", "driverId"),
    ("Constructor", "constructorId"),
    ("Circuit", "circuitId"),
    ("Season", "year"),
    ("Status", "statusId"),
    ("Race", "raceId"),
    ("Result", "resultId"),
    ("Qualifying", "qualifyId"),
    ("PitStop", "eventId"),
]


def create_constraints(session):
    for label, key in CONSTRAINTS:
        session.run(
            f"CREATE CONSTRAINT {label.lower()}_{key.lower()}_unique IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE"
        ).consume()
    session.run("CALL db.awaitIndexes()").consume()


def batches(rows, size=BATCH_SIZE):
    for i in range(0, len(rows), size):
        yield rows[i:i + size]


def merge_nodes(session, label, key, rows):
    query = (
        f"UNWIND $rows AS row "
        f"MERGE (n:{label} {{{key}: row.id}}) "
        f"SET n = row.props"
    )
    for chunk in batches(rows):
        session.execute_write(lambda tx, c=chunk: tx.run(query, rows=c).consume())
    print(f"  {label:<12} {len(rows):>7} nodes")


def merge_relationships(session, rel_type, src_label, src_key, dst_label, dst_key, rows):
    query = (
        f"UNWIND $rows AS row "
        f"MATCH (a:{src_label} {{{src_key}: row.a}}) "
        f"MATCH (b:{dst_label} {{{dst_key}: row.b}}) "
        f"MERGE (a)-[:{rel_type}]->(b)"
    )
    for chunk in batches(rows):
        session.execute_write(lambda tx, c=chunk: tx.run(query, rows=c).consume())
    print(f"  ({src_label})-[:{rel_type}]->({dst_label}) {len(rows):>7} rows")


def build_graph(session):
    print("Creating constraints ...")
    create_constraints(session)

    # 1. Parent (entity) nodes -- must exist before any fact node links to them
    print("Loading entity nodes ...")
    merge_nodes(session, "Driver", "driverId", driver_rows())
    merge_nodes(session, "Constructor", "constructorId", constructor_rows())
    merge_nodes(session, "Circuit", "circuitId", circuit_rows())
    merge_nodes(session, "Season", "year", season_rows())
    merge_nodes(session, "Status", "statusId", status_rows())
    merge_nodes(session, "Race", "raceId", race_rows())

    # 2. Race -> Circuit / Season
    print("Linking races ...")
    merge_relationships(session, "AT_CIRCUIT", "Race", "raceId", "Circuit", "circuitId",
                        link_rows("races.csv", "raceId", "circuitId"))
    merge_relationships(session, "IN_SEASON", "Race", "raceId", "Season", "year",
                        link_rows("races.csv", "raceId", "year"))

    # 3. Fact nodes
    print("Loading fact nodes ...")
    merge_nodes(session, "Result", "resultId", result_rows())
    merge_nodes(session, "Qualifying", "qualifyId", qualifying_rows())
    merge_nodes(session, "PitStop", "eventId", pitstop_rows())

    # 4. Fact -> parent relationships
    print("Linking fact nodes ...")
    for rel, dst_label, dst_key, col in [
        ("FOR_RACE", "Race", "raceId", "raceId"),
        ("BY_DRIVER", "Driver", "driverId", "driverId"),
        ("FOR_CONSTRUCTOR", "Constructor", "constructorId", "constructorId"),
        ("HAS_STATUS", "Status", "statusId", "statusId"),
    ]:
        merge_relationships(session, rel, "Result", "resultId", dst_label, dst_key,
                            link_rows("results.csv", "resultId", col))

    for rel, dst_label, dst_key, col in [
        ("FOR_RACE", "Race", "raceId", "raceId"),
        ("BY_DRIVER", "Driver", "driverId", "driverId"),
        ("FOR_CONSTRUCTOR", "Constructor", "constructorId", "constructorId"),
    ]:
        merge_relationships(session, rel, "Qualifying", "qualifyId", dst_label, dst_key,
                            link_rows("qualifying.csv", "qualifyId", col))

    for rel, dst_label, dst_key, col in [
        ("FOR_RACE", "Race", "raceId", "raceId"),
        ("BY_DRIVER", "Driver", "driverId", "driverId"),
    ]:
        merge_relationships(session, rel, "PitStop", "eventId", dst_label, dst_key,
                            link_rows("pit_stops.csv", None, col, id_is_event=True))


def report_totals(session):
    nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
    rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
    print(f"\nGraph now has {nodes:,} nodes (expected {EXPECTED_NODES:,}) "
          f"and {rels:,} relationships (expected {EXPECTED_RELATIONSHIPS:,}).")
    if nodes != EXPECTED_NODES or rels != EXPECTED_RELATIONSHIPS:
        print("WARNING: counts differ from the expected totals. If the database held other "
              "data before this run, those nodes/relationships are included in the totals.")


def main():
    config = read_config()
    database = config.get("DATABASE")  # optional; never hardcoded
    driver = GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))
    try:
        driver.verify_connectivity()
        session_args = {"database": database} if database else {}
        with driver.session(**session_args) as session:
            build_graph(session)
            report_totals(session)
    finally:
        driver.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # readable failure instead of a long traceback
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
