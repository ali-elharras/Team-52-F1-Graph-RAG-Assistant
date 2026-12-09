"""Drives the Streamlit app without a browser (streamlit.testing): both views, the driver and race boxes,
refused input, and forced language-model failures. Prints PASS or FAIL for each check."""
import os

from streamlit.testing.v1 import AppTest

import llm

failed = []


def check(name, condition, detail=""):
    print(f"{'PASS' if condition else 'FAIL'}  {name}  {detail}", flush=True)
    if not condition:
        failed.append(name)


def start():
    at = AppTest.from_file("app.py", default_timeout=400)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def ok(at):
    assert not at.exception, [e.value for e in at.exception]
    return at


def ask(at, text):
    ok(at.chat_input[0].set_value(text).run())
    return at.session_state["history"][-1]


def box(at, label):
    return [s for s in at.selectbox if s.label.startswith(label)][0]


def predict(at):
    ok([b for b in at.button if b.label == "Predict"][0].click().run())


def field(at, label):
    return [t for t in at.text_input if t.label.startswith(label)][0]


# ------------------------------------------------------------ chat view
at = start()
check("app loads on the chat view", at.sidebar.radio[0].value == "Chat")
item = ask(at, "Who won the 2019 German Grand Prix?")
check("question is answered by two models", item["turn"]["kind"] == "answer" and len(item["answers"]) == 2,
      str([a["ok"] for a in item["answers"]]))
check("retrieval trace is shown", [e.label for e in at.expander].count("Retrieval trace") == 1)
item = ask(at, "And in 2018?")
check("follow-up reuses the cache", item["turn"]["entities"].get("year") == 2018)
item = ask(at, "What is the weather in Cairo today?")
check("out of scope is refused without a trace",
      item["turn"]["kind"] == "refusal" and [e.label for e in at.expander].count("Retrieval trace") == 2)

# ------------------------------------------------------------ prediction view, arriving from the chat
ask(at, "Predict Norris at the 2024 Abu Dhabi Grand Prix starting 3rd")
check("prediction request opens the prediction view", at.sidebar.radio[0].value == "Prediction")
check("driver and race boxes are filled from the message",
      box(at, "Season").value == 2024 and box(at, "Grand Prix").value == "Abu Dhabi Grand Prix"
      and box(at, "Driver").value is not None and "from your message" in box(at, "Driver").label)
check("typed value is used and marked", field(at, "Grid position").value == "3"
      and "from your message" in field(at, "Grid position").label)
predict(at)
metrics = {m.label: m.value for m in at.metric}
check("prediction shows probability, class and actual finish",
      {"Podium probability", "Prediction", "Actual finish"} <= set(metrics), str(metrics))

# ------------------------------------------------------------ changing the boxes
before = field(at, "Driver career podium rate").value
driver = box(at, "Driver")
ok(driver.set_value(844).run())  # 844 = Charles Leclerc
check("choosing another driver loads their values", field(at, "Driver career podium rate").value != before,
      f"{before} -> {field(at, 'Driver career podium rate').value}")
season = box(at, "Season")
ok(season.set_value(2023).run())
gp = box(at, "Grand Prix")
ok(gp.set_value("Italian Grand Prix").run())
predict(at)
metrics = {m.label: m.value for m in at.metric}
check("chosen driver and race are predicted", metrics.get("Actual finish", "").startswith("P"), str(metrics))

# ------------------------------------------------------------ refused input
ok(field(at, "Grid position").set_value("40").run())
predict(at)
check("out of range value gives no probability", at.error and not at.metric)
ok(field(at, "Grid position").set_value("").run())
predict(at)
check("missing value gives no probability", at.error and not at.metric)

# manual entry from an empty form
at = start()
at.sidebar.radio[0].set_value("Prediction")
ok(at.run())
check("manual form starts empty", field(at, "Grid position").value == "" and box(at, "Driver").value is None)
predict(at)
check("empty form gives no probability", at.error and not at.metric)


# ------------------------------------------------------------ forced language-model failures
def failure(case):
    at = start()
    item = ask(at, "Who won the 2019 German Grand Prix?")
    shown = [e.value for e in at.error]
    check(f"{case}: both columns show only 'API connection error'", shown == [llm.API_ERROR] * 2, str(shown))
    check(f"{case}: both columns still show the facts",
          all("Max Verstappen" in a["answer"] and not a["ok"] for a in item["answers"]))
    ask(at, "Predict Norris at the 2024 Abu Dhabi Grand Prix")
    predict(at)
    text = " ".join(m.value for m in at.markdown)
    check(f"{case}: prediction still shown, with the error and a plain explanation",
          bool(at.metric) and [e.value for e in at.error] == [llm.API_ERROR] and "The model gives a" in text)


real_key = os.environ.get("GROQ_API_KEY")
os.environ["GROQ_API_KEY"] = "wrong-key-for-testing"
failure("wrong API key")
os.environ.pop("GROQ_API_KEY")
if real_key:
    os.environ["GROQ_API_KEY"] = real_key
real_loader, llm.load_secrets = llm.load_secrets, lambda: {}
failure("no API key")
llm.load_secrets = real_loader

print(f"\n{'ALL CHECKS PASSED' if not failed else 'FAILED: ' + ', '.join(failed)}")
