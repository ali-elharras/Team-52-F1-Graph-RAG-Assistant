"""LLM layer (section 3): grounded-answer prompt (persona, context, task), Groq calls, fallback wording."""
import json
import re
import time

from config import load_secrets

# Three families and three sizes, all on Groq's free tier
MODELS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "allam-2-7b"]
API_ERROR = "API connection error"

PERSONA = ("You are a careful Formula 1 statistician answering a fan. You only report what is in the data "
           "you are given and you never use your own memory of Formula 1.")

TASK = """Task:
- Answer the question using ONLY the context above.
- Quote numbers and names exactly as written in the results.
- If the context is not enough to answer, say so.
- State the scope of the figures (what the data covers and excludes), using the Scope line.
- Do not add any count, name or fact that is not in the context.
- Be conversational but precise, in at most 4 sentences (a short list is fine for several rows)."""

FEW_SHOT = """Examples of the expected style (the drivers are made up; never reuse their numbers):

Context: results = [{"driver": "Driver A", "races": 20, "wins": 3, "podiums": 7}]; Scope: Grand Prix results only.
Question: How did Driver A do?
Answer: Driver A entered 20 races, won 3 and finished on the podium 7 times. This counts Grand Prix results only.

Context: results = [{"constructor": "Team B", "entries": 40, "classified": 30, "reliability": 0.75}]; Scope: classified = finished or lapped.
Question: Was Team B reliable?
Answer: Team B had a classified finish in 30 of 40 entries (reliability 0.75). Here "classified" means finished or lapped.

Context: results = [{"driver": "Driver C", "points": 55}]; Scope: sprint points excluded.
Question: How many wins did Driver C have?
Answer: The retrieved data shows 55 points for Driver C but does not include wins, so I cannot say. Sprint points are excluded."""


def answer_messages(question, intent, entities, rows, scope, few_shot=False):
    system = PERSONA + ("\n\n" + FEW_SHOT if few_shot else "")
    context = (f"Context:\nUser question: {question}\nDetected intent: {intent}\n"
               f"Extracted entities: {json.dumps(entities, ensure_ascii=False)}\n"
               f"Results from the knowledge graph: {json.dumps(rows, ensure_ascii=False, default=str)}\n"
               f"Scope: {scope}")
    return [{"role": "system", "content": system}, {"role": "user", "content": context + "\n\n" + TASK}]


def fallback_answer(rows, scope):
    """Direct reading of the retrieved rows, used when no model is available."""
    lines = ["; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in row.items()) for row in rows[:10]]
    more = f"\n(+{len(rows) - 10} more rows)" if len(rows) > 10 else ""
    return "From the knowledge graph:\n" + "\n".join(f"- {line}" for line in lines) + more + f"\n\nScope: {scope}"


def _options(model):
    if model.startswith("openai/gpt-oss"):
        return {"reasoning_effort": "low", "include_reasoning": False}
    if model.startswith("qwen/"):
        return {"reasoning_effort": "none"}
    return {}


def call(model, messages, max_tokens=700, retries=0):
    """Return {ok, answer, latency, input_tokens, output_tokens, error}. Never raises."""
    key = load_secrets().get("GROQ_API_KEY")
    result = {"ok": False, "model": model, "answer": None, "latency": None,
              "input_tokens": None, "output_tokens": None, "error": None}
    if not key:
        result["error"] = "missing API key"
        return result
    try:
        from groq import Groq, RateLimitError
        client = Groq(api_key=key, max_retries=0, timeout=60)
        for attempt in range(retries + 1):
            try:
                start = time.perf_counter()
                reply = client.chat.completions.create(model=model, messages=messages, temperature=0,
                                                       max_completion_tokens=max_tokens, **_options(model))
                break
            except RateLimitError as error:
                if attempt == retries:
                    raise
                wait = float(error.response.headers.get("retry-after", 10))
                time.sleep(min(wait, 90) + 1)
        result["latency"] = round(time.perf_counter() - start, 3)
        text = reply.choices[0].message.content or ""
        result["answer"] = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        result["input_tokens"] = reply.usage.prompt_tokens
        result["output_tokens"] = reply.usage.completion_tokens
        result["ok"] = bool(result["answer"])
        if not result["ok"]:
            result["error"] = "empty answer"
    except Exception as error:  # the interface only ever shows "API connection error"
        result["error"] = f"{type(error).__name__}: {str(error)[:300]}"
    return result
