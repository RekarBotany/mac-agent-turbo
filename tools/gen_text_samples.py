"""Generate text samples in several languages from the local model (for draft-vocab coverage)."""
import json, sys, urllib.request, concurrent.futures as cf
base, out = sys.argv[1], sys.argv[2]
topics = ["education", "a family dinner", "starting a small business", "the history of a city", "a football match",
          "healthy food", "a mobile app for food delivery", "the weather this week", "a job interview", "travel tips"]
langs = {"Arabic": "باللغة العربية", "Iraqi Arabic dialect": "باللهجة العراقية",
         "Kurdish Sorani (Arabic script)": "بە کوردی سۆرانی", "Kurdish Badini (Kurmanji, Arabic script)": "ب کوردی بادینی",
         "Kurdish Kurmanji (Latin script)": "bi kurdî kurmancî", "Persian": "به فارسی", "Turkish": "Türkçe",
         "English": "in English"}
jobs = [(l, hint, t) for l, hint in langs.items() for t in topics]
def run(j):
    l, hint, t = j
    body = {"model": "qwen4", "messages": [{"role": "user", "content": f"Write about {t} {hint}. Write ~250 words in {l} only."}],
            "max_tokens": 450, "temperature": 0.8, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return {"lang": l, "topic": t, "text": json.load(r)["choices"][0]["message"]["content"]}
with cf.ThreadPoolExecutor(4) as ex:
    res = list(ex.map(run, jobs))
json.dump(res, open(out, "w"), ensure_ascii=False)
print(len(res), "samples,", sum(len(r["text"]) for r in res), "chars")
