"""Entity extraction (section 1.b): drivers, constructors, circuits, Grand Prix names, seasons.

The name lists come from the same CSVs that built the knowledge graph. Nothing is guessed:
a name that fits several drivers or circuits is returned as ambiguous so the app can ask."""
import re
import unicodedata

import pandas as pd

from config import DATA_RAW

CONSTRUCTOR_ALIASES = {  # alias -> constructorRef
    "redbull": "red_bull", "red bull racing": "red_bull", "rbr": "red_bull",
    "mercedes amg": "mercedes", "merc": "mercedes", "mercedes-amg": "mercedes", "silver arrows": "mercedes",
    "scuderia ferrari": "ferrari", "mclaren f1": "mclaren", "williams racing": "williams",
    "haas": "haas", "alpha tauri": "alphatauri", "toro rosso": "toro_rosso", "tororosso": "toro_rosso",
    "racing bulls": "rb", "visa rb": "rb", "alfa": "alfa", "alfa romeo": "alfa",
    "aston": "aston_martin", "astonmartin": "aston_martin", "racingpoint": "racing_point",
    "force india": "force_india", "kick sauber": "sauber", "alpine f1": "alpine",
}
CIRCUIT_ALIASES = {  # alias -> circuitRef
    "spa francorchamps": "spa", "spa": "spa", "monte carlo": "monaco", "interlagos": "interlagos",
    "sao paulo": "interlagos", "cota": "americas", "austin": "americas", "suzuka": "suzuka",
    "yas marina": "yas_marina", "abu dhabi": "yas_marina", "red bull ring": "red_bull_ring",
    "spielberg": "red_bull_ring", "imola": "imola", "mexico city": "rodriguez", "montreal": "villeneuve",
    "barcelona": "catalunya", "silverstone": "silverstone", "monza": "monza", "baku": "baku",
    "singapore": "marina_bay", "zandvoort": "zandvoort", "hockenheim": "hockenheimring",
    "nurburgring": "nurburgring", "hungaroring": "hungaroring", "budapest": "hungaroring",
    "jeddah": "jeddah", "lusail": "losail", "las vegas": "vegas", "miami": "miami",
    "melbourne": "albert_park", "albert park": "albert_park", "shanghai": "shanghai",
}
# Names that are also ordinary English words only count when written with a capital letter
COMMON_WORDS = {"may", "best", "day", "long", "love", "life", "first", "march", "win", "park", "hall",
                "wall", "gold", "fast", "pace", "grid", "race", "team", "driver", "star", "token", "rial",
                "super", "spirit", "arrows", "shadow", "force", "point", "ball", "cross", "brand", "mass",
                "field", "page", "read", "sharp", "key", "marr", "moss", "bell", "ring", "boro", "simtek"}
GP_COUNTRIES = {  # "Brazil GP" -> Brazilian Grand Prix
    "brazil": "brazilian", "britain": "british", "italy": "italian", "france": "french", "germany": "german",
    "spain": "spanish", "austria": "austrian", "belgium": "belgian", "netherlands": "dutch", "japan": "japanese",
    "china": "chinese", "australia": "australian", "canada": "canadian", "mexico": "mexican", "hungary": "hungarian",
}

def normalise(text):
    """Lower case, no accents, punctuation turned into spaces."""
    text = re.sub(r"[‐-―−]", " ", str(text))  # typographic hyphens and dashes
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"'s\b", " ", text.lower())
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


class Gazetteer:
    def __init__(self):
        read = lambda n: pd.read_csv(DATA_RAW / f"{n}.csv")
        drivers, constructors, circuits, races, results = map(
            read, ["drivers", "constructors", "circuits", "races", "results"])

        years = results.merge(races[["raceId", "year"]], on="raceId")
        self.driver_years = years.groupby("driverId")["year"].agg(set).to_dict()
        self.constructor_years = years.groupby("constructorId")["year"].agg(set).to_dict()
        self.races = races[["raceId", "year", "name", "circuitId", "date"]]

        self.driver_name = {r.driverId: f"{r.forename} {r.surname}" for r in drivers.itertuples()}
        self.constructor_name = dict(zip(constructors.constructorId, constructors.name))
        self.circuit_name = dict(zip(circuits.circuitId, circuits.name))

        self.driver_full, self.driver_surname = {}, {}
        for r in drivers.itertuples():
            self.driver_full.setdefault(normalise(f"{r.forename} {r.surname}"), set()).add(r.driverId)
            self.driver_surname.setdefault(normalise(r.surname), set()).add(r.driverId)

        self.constructors = {}
        ref_to_id = dict(zip(constructors.constructorRef, constructors.constructorId))
        for r in constructors.itertuples():
            name = normalise(r.name)
            names = {name, name.replace(" ", ""), name.replace(" f1 team", "")}
            ref = normalise(r.constructorRef)
            if ref not in self.driver_surname:  # "hill" is a driver, not the team Embassy Hill
                names.add(ref)
            for key in names:
                if len(key) > 2:
                    self.constructors.setdefault(key, set()).add(r.constructorId)
        for alias, ref in CONSTRUCTOR_ALIASES.items():
            if ref in ref_to_id:
                self.constructors[normalise(alias)] = {ref_to_id[ref]}

        self.circuits = {}
        ref_to_id = dict(zip(circuits.circuitRef, circuits.circuitId))
        for r in circuits.itertuples():
            full = normalise(r.name)
            short = " ".join(w for w in full.split() if w not in
                             {"circuit", "autodromo", "international", "de", "the", "grand", "prix", "street"})
            for key in {full, short, normalise(r.location)}:
                if len(key) > 2:
                    self.circuits.setdefault(key, set()).add(r.circuitId)
        for alias, ref in CIRCUIT_ALIASES.items():
            if ref in ref_to_id:
                self.circuits[normalise(alias)] = {ref_to_id[ref]}

        self.gp_names = {}
        for name in races["name"].unique():
            self.gp_names[normalise(name.replace("Grand Prix", ""))] = name
        for country, adjective in GP_COUNTRIES.items():
            self.gp_names[country] = self.gp_names[adjective]

    # ------------------------------------------------------------------ helpers
    def _find(self, text, table, taken, original):
        """Longest names first; each word of the message is used by one entity only."""
        found = []
        for key in sorted(table, key=len, reverse=True):
            if not key:
                continue
            for m in re.finditer(rf"(?<![a-z0-9]){re.escape(key)}(?![a-z0-9])", text):
                span = set(range(*m.span()))
                if span & taken:
                    continue
                if key in COMMON_WORDS and not re.search(rf"\b{key.title()}\b", original[1:]):
                    continue
                taken |= span
                found.append((m.start(), key))
        return [key for _, key in sorted(found)]

    def _years(self, text):
        out = {}
        year = r"(19[5-9]\d|20[0-4]\d)"
        m = re.search(rf"{year}\s*(?:and|to|until|till|through)\s*{year}", text) or \
            re.search(rf"{year} {year}", text)
        if m:
            a, b = sorted(map(int, m.groups()))
            return {"year_from": a, "year_to": b}
        if m := re.search(rf"before (?:the )?{year}", text):
            return {"year_to": int(m[1]) - 1}
        if m := re.search(rf"after (?:the )?{year}", text):
            return {"year_from": int(m[1]) + 1}
        if m := re.search(rf"since (?:the )?{year}", text):
            return {"year_from": int(m[1])}
        found = [int(y) for y in re.findall(rf"\b{year}\b", text)]
        if found:
            out["year"] = found[0]
        return out

    # ------------------------------------------------------------------ main
    def extract(self, message):
        """Return (entities, ambiguous). entities holds ids; ambiguous lists names needing a question."""
        text, taken, entities, ambiguous = normalise(message), set(), {}, []
        entities.update(self._years(text))
        wanted_years = set()
        if "year" in entities:
            wanted_years = {entities["year"]}
        elif "year_from" in entities and "year_to" in entities:
            wanted_years = set(range(entities["year_from"], entities["year_to"] + 1))

        # Grand Prix names ("German Grand Prix", "Miami GP")
        for key in sorted(self.gp_names, key=len, reverse=True):
            m = re.search(rf"(?<![a-z0-9]){re.escape(key)} (?:grand prix|gp)(?![a-z0-9])", text)
            if m:
                entities["grand_prix"] = self.gp_names[key]
                taken |= set(range(*m.span()))
                break

        # Order matters: full driver names, then teams and circuits, then lone surnames,
        # so "Williams" and "McLaren" are teams while "Bruce McLaren" is a driver
        drivers = [(key, self.driver_full[key]) for key in self._find(text, self.driver_full, taken, message)]

        for key in self._find(text, self.constructors, taken, message):
            ids = self.constructors[key]
            if len(ids) > 1 and wanted_years:
                ids = {i for i in ids if self.constructor_years.get(i, set()) & wanted_years} or ids
            if len(ids) == 1:
                entities.setdefault("constructors", []).append(int(next(iter(ids))))
            else:
                ambiguous.append({"type": "constructor", "text": key,
                                  "options": {int(i): self.constructor_name[i] for i in sorted(ids)}})

        for key in self._find(text, self.circuits, taken, message):
            ids = self.circuits[key]
            if len(ids) > 1 and wanted_years:
                held = set(self.races[self.races.year.isin(wanted_years)].circuitId)
                ids = (ids & held) or ids
            if len(ids) == 1:
                entities["circuit"] = int(next(iter(ids)))
            else:
                ambiguous.append({"type": "circuit", "text": key,
                                  "options": {int(i): self.circuit_name[i] for i in sorted(ids)}})
        drivers += [(key, self.driver_surname[key])
                    for key in self._find(text, self.driver_surname, taken, message)]
        drivers.sort(key=lambda d: text.find(d[0]))
        for key, ids in drivers:
            if len(ids) > 1 and wanted_years:  # only drivers who actually raced in the stated season(s)
                active = {i for i in ids if self.driver_years.get(i, set()) & wanted_years}
                ids = active or ids
            if len(ids) == 1:
                entities.setdefault("drivers", []).append(int(next(iter(ids))))
            else:
                ambiguous.append({"type": "driver", "text": key,
                                  "options": {int(i): self.driver_name[i] for i in sorted(ids)}})

        return entities, ambiguous

    def describe(self, entities):
        """Readable version of the ids, for the screen and the prompt."""
        out = {}
        if entities.get("drivers"):
            out["drivers"] = [self.driver_name[i] for i in entities["drivers"]]
        if entities.get("constructors"):
            out["constructors"] = [self.constructor_name[i] for i in entities["constructors"]]
        if entities.get("circuit"):
            out["circuit"] = self.circuit_name[entities["circuit"]]
        for key in ("grand_prix", "year", "year_from", "year_to"):
            if entities.get(key) is not None:
                out[key] = entities[key]
        return out
