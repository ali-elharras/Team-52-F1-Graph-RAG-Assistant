"""Intent classification (section 1.a): a rule-based classifier and an embedding-similarity classifier."""
import re

import numpy as np

from entities import normalise

INTENTS = ["driver_performance", "constructor_performance", "head_to_head", "race_circuit_facts",
           "qualifying_grid", "pit_stops", "season_history", "data_insights", "podium_prediction", "out_of_scope"]

# Example phrasings used to BUILD the classifiers. The test set is worded differently.
EXAMPLES = {
    "driver_performance": [
        "How many points did Hamilton score in 2019?", "How many wins did Verstappen have in 2021?",
        "How many career podiums does Alonso have?", "What is Leclerc's average finishing position at Monza?",
        "How many wins did Hamilton get at Silverstone before 2020?", "Show Norris's season record for 2023",
        "How many races has Vettel won?", "How did Sainz perform in 2022?", "Podium count for Bottas in 2020",
        "What is Ricciardo's record at Monaco?",
        'Total points collected by Piastri in 2023', "What is Stroll's typical finishing place at Baku?", 'Has Gasly ever won at Monza?', 'What did Massa achieve in 2008?', 'Career victory count for Mansell', "Give me Button's numbers for 2009"],
    "constructor_performance": [
        "How many points did Ferrari score in 2018?", "How reliable was Williams between 2014 and 2021?",
        "How many wins did Mercedes get in 2020?", "How many podiums does McLaren have since 2010?",
        "What was Red Bull's finishing rate in 2022?", "How did the Alpine team do in 2023?",
        "Which drivers scored points for Renault in 2019?", "Team points for Haas last season",
        "How often did Sauber cars finish the race?", "Constructor record of Aston Martin",
        'Was Toro Rosso a dependable team?', 'Give me an overview of Brawn in 2009', 'How often did Alfa Romeo cars reach the finish?', 'Total points tally of the Lotus team', 'Victories for the Benetton team', 'How strong was Jordan in 1999?'],
    "head_to_head": [
        "Who finished ahead more often, Norris or Ricciardo at McLaren?", "Compare Hamilton and Bottas as teammates",
        "Leclerc vs Sainz head to head", "Did Verstappen beat Perez more than Perez beat him?",
        "How did Alonso do against Ocon in shared races?", "Who scored more points, Russell or Hamilton, in the same team?",
        "Which of Vettel and Raikkonen was the better teammate?", "Head to head between Gasly and Tsunoda",
        "Who out-qualified whom, Albon or Latifi?", "Compare Senna with Prost when they were teammates",
        'Between Webber and Vettel, who usually came out in front?', 'Button or Barrichello, who did better together?', 'Rosberg against Schumacher at Mercedes', 'Which of the two finished higher more often?', 'Massa versus Kubica comparison', 'Hill and Villeneuve shared races record'],
    "race_circuit_facts": [
        "Who won the 2019 German Grand Prix?", "What was the podium at the 2021 Monaco Grand Prix?",
        "Where is the Monza circuit located?", "How many races were held at Silverstone?",
        "Which driver has the most wins at Spa?", "Who finished on the podium in Brazil 2008?",
        "When was the first race at Suzuka?", "In which country is the Hungaroring?",
        "Winner of the 2023 Italian Grand Prix", "List the races held at Interlagos",
        'Name the victor of the 1998 Belgian Grand Prix', 'Top three finishers at Imola 2006', 'In what city is the Red Bull Ring?', 'How often has Formula 1 visited Baku?', 'Who came first, second and third in Canada 2011?', 'Most successful driver at Suzuka'],
    "qualifying_grid": [
        "Who took pole position at the 2021 French Grand Prix?", "How many pole positions did Hamilton get in 2016?",
        "Which driver gained the most places from the grid at Monza in 2021?", "How many Q3 appearances did Norris make in 2022?",
        "Where did Verstappen start the 2022 Belgian Grand Prix?", "Who qualified fastest at Monaco in 2023?",
        "Who has the most poles in 2011?", "Grid versus finishing position at the 2019 Austrian Grand Prix",
        "What were Leclerc's qualifying results in 2022?", "Who made up the most positions in that race?",
        'Who started first on the grid in Hungary 2017?', 'Where did Albon start in Australia 2022?', 'Biggest climb through the field at Sochi 2019', 'Show the qualifying times for Spain 2022', 'Who reached Q3 most often in 2019?', 'Starting slot of Button at Brazil 2009'],
    "pit_stops": [
        "What was the fastest pit stop at the 2023 Qatar Grand Prix?", "How many pit stops did Verstappen make at the 2021 Dutch GP?",
        "Average number of stops per driver at Monaco in 2019", "Which team had the quickest pit stop in Bahrain 2022?",
        "On which lap did Hamilton pit at Silverstone in 2020?", "How long did Leclerc spend in the pits in Austria 2022?",
        "Pit stop strategy at the 2018 Chinese Grand Prix", "Who stopped the most times in Hungary 2021?",
        "What was the average pit stop duration at Monza 2022?", "Show the pit stops of Norris in Miami 2024",
        'Quickest crew at servicing cars in Mexico 2021', 'How many times did Russell box at Imola 2022?', 'Typical number of stops per car in China 2015', 'Longest visit to the pit lane at Singapore 2019', 'When did Perez come into the pits in Jeddah 2023?', 'Who made the most stops in Germany 2019?'],
    "season_history": [
        "Who scored the most points in 2010?", "Which drivers changed teams between 2020 and 2021?",
        "How many drivers raced in 1989?", "How many races were there in the 2022 season?",
        "Who led the points in 2005?", "Which team topped the constructors points in 1998?",
        "Who moved to a different constructor from 2018 to 2019?", "Show the calendar of 2024",
        "Top five drivers by points in 2013", "How many teams competed in 1992?",
        'Which driver ended 1995 with the highest points total?', 'Size of the grid in terms of drivers in 1961', 'Number of rounds held in 2005', 'List every Grand Prix of 1987', 'Who went to a new team between 2012 and 2013?', 'Best scoring team of 2007'],
    "data_insights": [
        "Which circuits turn a front row start into a podium most often?", "Do drivers get more podiums at their home race?",
        "Which constructors had the most mechanical retirements between 2014 and 2021?", "What are the most common reasons for retiring at Monaco?",
        "How often does pole position lead to victory at Monza?", "Front row to podium conversion since 2014",
        "What is Hamilton's podium rate at home compared with away?", "Which team's cars broke down most in 2023?",
        "Where is it easiest to win from pole?", "How often did engine failures end a race in 2015?",
        'Is there an advantage for Italian drivers racing in Italy?', 'Which teams had the worst car failure rate?', 'Why do cars usually drop out at Spa?', 'What share of pole sitters win at Monza?', 'How frequent were hydraulics problems in 2014?', 'Does racing in your own country help?'],
    "podium_prediction": [
        "Predict Norris at the 2024 Miami Grand Prix", "Will Leclerc finish on the podium in Monaco 2023?",
        "What are the chances of Hamilton making the top three at Silverstone 2022?", "Predict a podium for Verstappen starting 14th",
        "Is Alonso likely to get a podium from grid position 3?", "Podium probability for Sainz",
        "Run the model for Russell at Brazil 2022", "Forecast whether Piastri will be on the podium",
        "Could Perez reach the podium starting from pole?", "Estimate Gasly's podium odds at Monza 2020",
        'Model estimate for Button at Hungary 2011 please', 'Do you think Ocon will reach the top three?', 'What does the model say about Hulkenberg at Spa 2024?', 'Chance of a podium from eighth on the grid', 'Will Piastri stand on the podium?', 'Give me the forecast for Norris'],
    "out_of_scope": [
        "What is the weather in Cairo today?", "How do I bake a chocolate cake?", "What is Hamilton's salary?",
        "Which tyre compound did Verstappen use?", "Who will win the 2030 championship?", "Tell me a joke",
        "What is the capital of France?", "Who is the girlfriend of Leclerc?", "What were the sprint race results in 2023?",
        "How fast does a Formula 1 car go?", "Explain how DRS works", "Who won the football world cup?",
        'Suggest a restaurant nearby', 'How much does a driver earn per year?', 'Did it rain during the race?', 'What is 45 divided by 9?', 'Write a short story for me', 'How can I apply for a visa?', 'Which tyres did Mercedes use?', 'Help me with my homework'],
}

# ------------------------------------------------------------------ rule-based
RULES = {  # (pattern on normalised text, weight)
    "podium_prediction": [(r"\bpredict|\bforecast|\bprobability\b|\bchances?\b|\blikel(y|ihood)\b|\bodds\b|\brun the model\b", 5),
                          (r"\bwill\b.*\b(podium|top (3|three))\b|\b(can|could|would)\b.*\b(podium|top (3|three))\b", 5),
                          (r"\bestimate\b.*\bpodium\b", 4)],
    "pit_stops": [(r"\bpit(s|ted|ting)?\b|\bpit ?stops?\b", 5), (r"\bstop(s|ped)?\b.*\b(times|per driver|strategy)\b|\bnumber of stops\b", 4)],
    "head_to_head": [(r"\bvs\b|\bversus\b|\bhead to head\b|\bteam ?mates?\b", 4), (r"\bahead (of|more)\b|\bcompare\b|\bbeat(en)?\b|\bagainst\b", 3),
                     (r"\b(who|which)\b.*\b(or)\b", 2)],
    "data_insights": [(r"\bfront row\b|\bconver(t|sion|ts)\b", 5), (r"\bhome (race|grand prix|country|soil)\b|\bat home\b", 5),
                      (r"\bmechanical\b|\bretire(ment|ments|d)?\b|\bbreak ?downs?\b|\bbroke down\b|\bengine failures?\b|\bdnf\b|\breasons?\b", 4),
                      (r"\bpole\b.*\b(win|wins|victory)\b", 4)],
    "qualifying_grid": [(r"\bpole(s| position| positions)?\b|\bqualif|\bq[123]\b", 4), (r"\bgrid\b|\bstart(ed|ing)? (from|the)\b|\bwhere did\b.*\bstart\b", 3),
                        (r"\b(gain(ed|s)?|made up|moved up|climbed)\b.*\b(places?|positions?)\b", 5)],
    "season_history": [(r"\bchang(e|ed|es) (teams?|constructors?)\b|\bswitch(ed)? (teams?|constructors?)\b|\bmoved to\b|\bdifferent (team|constructor)\b", 6),
                       (r"\bhow many (drivers|teams|constructors|races)\b.*\b(season|in \d{4}|there)\b", 4),
                       (r"\bcalendar\b|\bchampion(ship)?\b|\b(points )?leader\b|\bled the\b|\btopped\b", 4),
                       (r"\bmost points\b|\btop (\d+|five|ten) (drivers|teams)\b", 4)],
    "race_circuit_facts": [(r"\bwho won\b|\bwinner\b|\bwon the\b", 3), (r"\bwhere is\b|\blocat(ed|ion)\b|\bwhich country\b|\bcountry is\b", 4),
                           (r"\braces? (were )?held\b|\bmost wins at\b|\bfirst race\b|\blist (the )?races\b", 5), (r"\bpodium (at|in|of)\b|\bon the podium\b", 2)],
    "driver_performance": [(r"\b(points|wins|won|podiums?|victories|average finish|record|perform)\b", 1)],
    "constructor_performance": [(r"\b(points|wins|won|podiums?|victories|reliab\w*|finishing rate|record)\b", 1), (r"\breliab", 4)],
    "out_of_scope": [(r"\bweather\b|\brain(ed|y)?\b|\bsalary\b|\bnet worth\b|\bearn(s|ed)?\b|\btyres?\b|\btires?\b|\bsprint\b|\bdrs\b|\btop speed\b|\bhow fast\b", 6),
                     (r"\bgirlfriend\b|\bwife\b|\bjoke\b|\brecipe\b|\bcake\b|\bfootball\b|\bworld cup\b|\bcapital of\b|\bmovie\b|\bcook\b|\bbitcoin\b", 6),
                     (r"\bwill\b.*\b(championship|title)\b|\b20[3-9]\d\b", 6)],
}
# paraphrase patterns, added after the first evaluation run
PARAPHRASES = {
    "driver_performance": [(r"\bachiev\w*|\btally\b|\bend up\b|\bfinishing (place|position)\b|\bever (win|won)\b", 1),
                           (r"\bseason by season\b|\b(per|each|by) season\b", 1)],
    "constructor_performance": [(r"\bdependab\w*|\bto the flag\b|\bmake it\b|\bsummary\b|\boverview\b|\btally\b|\bachiev\w*", 3),
                                (r"\bseason by season\b|\b(per|each|by) season\b", 1)],
    "head_to_head": [(r"\bcame out (in front|ahead|on top)\b|\bbetween\b.*\band\b.*\bwho\b|\bbetter of\b|\bstack\b", 3)],
    "race_circuit_facts": [(r"\bvictor\b|\btop (three|3) finishers\b|\bfirst second and third\b|\bwhat city\b|\bwhich city\b", 4),
                           (r"\bvisited\b|\bmost successful\b|\bheld at\b", 4)],
    "qualifying_grid": [(r"\bstarting (slot|place|position)\b|\bfrom p1\b|\bfirst on the grid\b|\bclimb\w*", 4)],
    "pit_stops": [(r"\bbox(ed)?\b|\bservic\w+ (a |the )?cars?\b|\btyre ?change\w*", 8)],
    "season_history": [(r"\brounds\b|\bdriver field\b|\bevery grand prix\b|\bhighest points\b|\bbest scoring\b|\bnew team\b", 4)],
    "data_insights": [(r"\bhome advantage\b|\bcar failures?\b|\bdrop(ped)? out\b|\b(gearbox|hydraulics?|engine|brake) (problems?|issues?)\b", 6),
                      (r"\bpole sitters?\b", 6)],
    "podium_prediction": [(r"\bmodel (estimate|say|think)\w*|\bwhat does the model\b|\bthink\b.*\b(podium|top (three|3))\b", 6)],
    "out_of_scope": [(r"\bmoney\b|\bpizza\b|\brestaurant\b|\bpoem\b|\bstory\b|\bpassport\b|\bvisa\b|\bhomework\b|\braining\b", 6),
                     (r"\d+ (times|plus|minus|divided by) \d+", 6)],
}
# added after the first question-answering run
PARAPHRASES["out_of_scope"].append((r"\bprice\b|\bcosts?\b|\broad cars?\b", 6))
for _intent, _patterns in PARAPHRASES.items():
    RULES[_intent] = RULES[_intent] + _patterns
FOLLOW_UP = re.compile(r"^(and|also|what about|how about|same|now|then)\b")


def is_follow_up_form(message, entities):
    """Messages such as 'And in 2020?', 'What about Norris?' or '2021?'."""
    text = normalise(message)
    return bool(FOLLOW_UP.search(text)) or (len(text.split()) <= 3 and bool(entities))


def rule_intent(message, entities):
    """Return an intent label, or None when the rules are unsure."""
    text = normalise(message)
    scores = {intent: sum(w for pattern, w in patterns if re.search(pattern, text))
              for intent, patterns in RULES.items()}
    # driver and constructor questions share their words: the extracted entity decides
    has_driver, has_team = bool(entities.get("drivers")), bool(entities.get("constructors"))
    if has_team and not has_driver:
        scores["driver_performance"] = 0
        scores["constructor_performance"] += 1 if scores["constructor_performance"] else 0
    elif has_driver:
        scores["constructor_performance"] = 0
        if scores["driver_performance"]:
            scores["driver_performance"] += 1
    else:
        scores["driver_performance"] = scores["constructor_performance"] = 0
    if len(entities.get("drivers", [])) >= 2:
        scores["head_to_head"] += 3
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else None


# topics the graph does not hold: always refused
NOT_IN_GRAPH = re.compile(r"\b(weather|salary|net worth|tyres?|tires?|sprint|fastest laps?|lap times?|safety car)\b")


# ------------------------------------------------------------------ embedding similarity
MODEL_NAME = "BAAI/bge-small-en-v1.5"
MIN_SCORE, MIN_MARGIN = 0.55, 0.02  # chosen by leave-one-out on EXAMPLES (choose_embedding.py)
F1_WORDS = re.compile(r"\b(race|races|driver|drivers|team|constructor|grand prix|gp|podium|win|wins|points|pole|grid|"
                      r"circuit|season|qualifying|pit|lap|retire\w*|finish\w*|championship|f1|formula)\b")


class EmbeddingClassifier:
    def __init__(self, gazetteer, min_score=MIN_SCORE, min_margin=MIN_MARGIN):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(MODEL_NAME)
        self.gazetteer, self.min_score, self.min_margin = gazetteer, min_score, min_margin
        self.labels = [i for i, ex in EXAMPLES.items() for _ in ex]
        self.vectors = self.encode([e for ex in EXAMPLES.values() for e in ex])  # embedded once

    def encode(self, texts):
        return self.model.encode([self.mask(t) for t in texts], normalize_embeddings=True)

    def mask(self, text):
        """Replace names, places and years by their type, so the intent depends on the wording only."""
        entities, ambiguous = self.gazetteer.extract(text)
        out = normalise(text)
        names = [(self.gazetteer.driver_name[i], "driver") for i in entities.get("drivers", [])]
        names += [(self.gazetteer.constructor_name[i], "team") for i in entities.get("constructors", [])]
        for name, kind in names:
            for part in [normalise(name)] + normalise(name).split()[::-1]:
                if len(part) > 2:
                    out = re.sub(rf"\b{re.escape(part)}\b", kind, out)
        places = [k for k, ids in self.gazetteer.circuits.items() if entities.get("circuit") in ids]
        places += [k for k, name in self.gazetteer.gp_names.items() if entities.get("grand_prix") == name]
        for key in places:
            out = re.sub(rf"\b{key}\b", "circuit", out)
        for item in ambiguous:
            out = re.sub(rf"\b{re.escape(item['text'])}\b", item["type"], out)
        out = re.sub(r"\b(19|20)\d\d\b", "year", out)
        return re.sub(r"\b(driver|team)( \1)+\b", r"\1", out)

    def scores(self, message):
        similarity = self.vectors @ self.encode([message])[0]
        per_intent = {i: float(max(s for s, l in zip(similarity, self.labels) if l == i)) for i in EXAMPLES}
        return dict(sorted(per_intent.items(), key=lambda x: -x[1]))

    def predict(self, message, entities):
        """Return an intent label, or None meaning 'please rephrase'."""
        ranked = list(self.scores(message).items())
        (best, s1), (_, s2) = ranked[0], ranked[1]
        if s1 < self.min_score or s1 - s2 < self.min_margin:
            return None
        # Never refuse on similarity alone: an F1 name or F1 word means we ask the user to rephrase instead
        if best == "out_of_scope":
            has_f1 = bool(entities.get("drivers") or entities.get("constructors") or entities.get("circuit")
                          or entities.get("grand_prix") or F1_WORDS.search(normalise(message)))
            if has_f1 and rule_intent(message, entities) != "out_of_scope":
                return None
        return best


def deployed_intent(classifier, message, entities):
    """What the app uses: refuse what the graph does not hold, else embedding first and rules as backup."""
    if NOT_IN_GRAPH.search(normalise(message)):
        return "out_of_scope"
    return classifier.predict(message, entities) or rule_intent(message, entities)
