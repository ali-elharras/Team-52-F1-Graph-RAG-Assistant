"""Pre-race features, computed from the Milestone 1 CSVs with the Milestone 1 leakage rules.
The cleaning, grain and feature code is the same as in the Milestone 1 notebook."""
import numpy as np
import pandas as pd

from config import DATA_RAW

TABLES = ["circuits", "constructors", "drivers", "races", "results", "qualifying", "status",
          "driver_standings", "constructor_standings"]

MECHANICAL = {
    "Engine", "Gearbox", "Suspension", "Electrical", "Transmission", "Brakes", "Clutch", "Fuel system",
    "Turbo", "Hydraulics", "Overheating", "Ignition", "Oil leak", "Throttle", "Halfshaft", "Wheel",
    "Oil pressure", "Differential", "Fuel pump", "Handling", "Steering", "Radiator", "Fuel leak",
    "Power Unit", "Injection", "Fuel pressure", "Wheel bearing", "Water leak", "Alternator", "Mechanical",
    "Chassis", "Exhaust", "Driveshaft", "Battery", "Heat shield fire", "Axle", "Power loss", "Distributor",
    "Oil pump", "Electronics", "Broken wing", "Oil pipe", "Rear wing", "Vibrations", "Water pressure",
    "Wheel nut", "Magneto", "Water pump", "Technical", "Pneumatics", "Fuel", "ERS", "Undertray",
    "Wheel rim", "Spark plugs", "Fuel pipe", "Water pipe", "Track rod", "Fire", "Drivetrain",
    "Supercharger", "Driver Seat", "Seat", "Engine fire", "Oil line", "Launch control", "Crankshaft",
    "Safety belt", "CV joint", "Engine misfire", "Brake duct", "Cooling system", "Tyre",
}
ACCIDENT_OR_DRIVER = {"Accident", "Collision", "Spun off", "Collision damage", "Damage", "Debris",
                      "Puncture", "Tyre puncture", "Front wing", "Fatal accident", "Stalled"}
OTHER = {"Not classified", "Disqualified", "Excluded", "Withdrew", "Retired", "Physical", "Driver unwell",
         "Injury", "Injured", "Eye injury", "Illness", "Out of fuel", "Fuel rig", "Refuelling", "Not restarted"}

def status_category(status):
    if status == "Finished" or status.startswith("+"):
        return "finished"
    if status in MECHANICAL:
        return "mechanical"
    if status in ACCIDENT_OR_DRIVER:
        return "accident / driver"
    if status in OTHER:
        return "other"
    return "UNMAPPED"


def time_to_seconds(value):
    if pd.isna(value):
        return np.nan
    seconds = 0.0
    for part in str(value).split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def load_clean():
    clean = {name: pd.read_csv(DATA_RAW / f"{name}.csv", na_values=[r"\N", ""], keep_default_na=False)
             for name in TABLES}
    clean["races"]["date"] = pd.to_datetime(clean["races"]["date"])
    q = clean["qualifying"]
    for col in ["q1", "q2", "q3"]:
        q[f"{col}_sec"] = q[col].map(time_to_seconds)
    for col in ["q1_sec", "q2_sec", "q3_sec"]:
        too_slow = q[col] > 1.5 * q.groupby("raceId")[col].transform("min")
        q.loc[too_slow, col] = np.nan
    return clean


def build_base(clean):
    """One row per driver per race: no Indianapolis 500, no non-starters, best row for shared drives."""
    base = (clean["results"]
            .merge(clean["races"][["raceId", "year", "round", "date", "circuitId", "name"]], on="raceId")
            .merge(clean["status"], on="statusId")
            .rename(columns={"name": "race_name"}))
    base["podium"] = (base["positionOrder"] <= 3).astype(int)
    base = base[base["race_name"] != "Indianapolis 500"]
    non_starter = base["positionText"].isin(["F", "W"]) | ((base["grid"] == 0) & (base["laps"] == 0))
    base = base[~non_starter]
    base = (base.sort_values(["raceId", "driverId", "positionOrder"])
                .drop_duplicates(["raceId", "driverId"])
                .reset_index(drop=True))
    base["status_group"] = base["status"].map(status_category)
    return base


def past_mean(values, groups, window):
    return values.groupby(groups).transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())

def past_sum(values, groups, window):
    return values.groupby(groups).transform(lambda s: s.shift(1).rolling(window, min_periods=1).sum())

def build_features(base_df, clean):
    df = base_df.sort_values(["date", "raceId"]).reset_index(drop=True)
    f = df[["raceId", "driverId", "constructorId", "circuitId", "year", "round", "date", "podium"]].copy()

    f["field_size"] = f.groupby("raceId")["driverId"].transform("size")
    f["grid_pos"] = df["grid"].where(df["grid"] > 0, f["field_size"])

    q = clean["qualifying"][["raceId", "driverId", "position", "q1_sec"]].rename(columns={"position": "quali_pos"})
    q["q1_gap_pct"] = (q["q1_sec"] / q.groupby("raceId")["q1_sec"].transform("min") - 1) * 100
    f = f.merge(q[["raceId", "driverId", "quali_pos", "q1_gap_pct"]], on=["raceId", "driverId"], how="left")
    f["has_quali"] = f["quali_pos"].notna().astype(int)
    f["grid_penalty"] = f["grid_pos"] - f["quali_pos"]

    f["drv_podium_rate_last5"] = past_mean(f["podium"], f["driverId"], 5)
    f["drv_avg_finish_last5"] = past_mean(df["positionOrder"], f["driverId"], 5)
    f["drv_races_before"] = f.groupby("driverId").cumcount()
    f["drv_career_podium_rate"] = f.groupby("driverId")["podium"].transform(lambda s: s.shift(1).expanding().mean())

    f["_finish"] = df["positionOrder"]
    f["_mech"] = (df["status_group"] == "mechanical").astype(int)
    con = (f.groupby(["constructorId", "raceId", "date"], as_index=False)
            .agg(podiums=("podium", "sum"), cars=("podium", "size"), best=("_finish", "min"), mech=("_mech", "sum"))
            .sort_values("date"))
    team = con["constructorId"]
    con["con_podium_rate_last5"] = past_sum(con["podiums"], team, 5) / past_sum(con["cars"], team, 5)
    con["con_best_finish_last5"] = past_mean(con["best"], team, 5)
    con["con_mech_dnf_rate_last10"] = past_sum(con["mech"], team, 10) / past_sum(con["cars"], team, 10)
    f = f.merge(con.drop(columns=["date", "podiums", "cars", "best", "mech"]), on=["constructorId", "raceId"], how="left")

    races = clean["races"].sort_values(["year", "round"])
    prev_race = dict(zip(races["raceId"], races.groupby("year")["raceId"].shift(1)))
    f["prev_raceId"] = f["raceId"].map(prev_race)

    ds = clean["driver_standings"].rename(columns={"raceId": "prev_raceId", "position": "drv_champ_pos_before",
                                                   "wins": "drv_season_wins_before"})
    cs = clean["constructor_standings"].rename(columns={"raceId": "prev_raceId", "position": "con_champ_pos_before"})
    f = f.merge(ds[["prev_raceId", "driverId", "drv_champ_pos_before", "drv_season_wins_before"]],
                on=["prev_raceId", "driverId"], how="left")
    f = f.merge(cs[["prev_raceId", "constructorId", "con_champ_pos_before"]],
                on=["prev_raceId", "constructorId"], how="left")
    f["drv_season_wins_before"] = f["drv_season_wins_before"].fillna(0)

    return f.drop(columns=["_finish", "_mech", "prev_raceId"])


FEATURE_GROUPS = {
    "grid":             ["grid_pos"],
    "qualifying":       ["q1_gap_pct", "grid_penalty", "has_quali"],
    "driver_form":      ["drv_podium_rate_last5", "drv_avg_finish_last5", "drv_races_before", "drv_career_podium_rate"],
    "constructor_form": ["con_podium_rate_last5", "con_best_finish_last5", "con_mech_dnf_rate_last10"],
    "standings":        ["drv_champ_pos_before", "drv_season_wins_before", "con_champ_pos_before"],
    "context":          ["field_size"],
}
FEATURES = [col for group in FEATURE_GROUPS.values() for col in group]
TARGET = "podium"


def build_feature_table():
    """Return (feature table, clean tables)."""
    clean = load_clean()
    return build_features(build_base(clean), clean), clean
