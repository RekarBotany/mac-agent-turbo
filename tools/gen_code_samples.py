"""Generate code samples from the local model in many languages (draft-vocab coverage)."""
import json, sys, urllib.request, concurrent.futures as cf
base, out = sys.argv[1], sys.argv[2]
langs = ["Python", "TypeScript", "JavaScript (React)", "Go", "Rust", "Java", "Kotlin", "Swift", "C++", "C", "C#", "PHP",
         "Ruby", "SQL (PostgreSQL)", "Bash", "HTML and CSS", "Dart (Flutter)", "Lua", "YAML (GitHub Actions)", "Dockerfile"]
tasks = ["a REST API endpoint with input validation and error handling", "a small CLI tool that reads a CSV file and prints statistics",
         "unit tests for a shopping cart class", "a function that retries HTTP requests with exponential backoff"]
jobs = [(l, t) for l in langs for t in tasks]
def run(j):
    l, t = j
    body = {"model": "qwen4", "messages": [{"role": "user", "content": f"Write {t} in {l}. Code only, with brief comments."}],
            "max_tokens": 500, "temperature": 0.7, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return {"lang": l, "task": t, "text": json.load(r)["choices"][0]["message"]["content"]}
with cf.ThreadPoolExecutor(4) as ex:
    res = list(ex.map(run, jobs))
json.dump(res, open(out, "w"), ensure_ascii=False)
print(len(res), "samples,", sum(len(r["text"]) for r in res), "chars")
