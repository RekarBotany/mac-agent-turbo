#!/usr/bin/env python3
# Run with the oMLX venv python (needs tokenizers). Example:
#   ML_SAMPLES=text.json:code.json CORPUS_DIRS=~/src/llama.cpp:~/src/omlx/omlx python tools/build_draft_vocab.py MODEL_DIR data/qwen4-draft-vocab.txt
"""Build a draft vocabulary (token ids, most useful first) for the pruned MTP draft head.
usage: build_draft_vocab.py MODEL_DIR OUT.txt [extra ranked-id files...]
Sources: oMLX calibration data (non-CJK categories), multilingual samples JSON (ML_SAMPLES env),
chat-template special tokens, and optional extra ranked id lists (first 32768 of each)."""
import json, os, sys, collections
from tokenizers import Tokenizer
model, out, extras = sys.argv[1], sys.argv[2], sys.argv[3:]
tok = Tokenizer.from_file(os.path.join(model, 'tokenizer.json'))
cnt = collections.Counter()
cal = json.load(open(os.path.join(os.environ.get('OMLX_DIR', os.path.expanduser('~/src/omlx')), 'omlx/oqe_calibration_data.json')))
for cat, items in cal.items():
    if cat in ('zh', 'ja', 'ko'): continue
    for it in items:
        text = it if isinstance(it, str) else json.dumps(it, ensure_ascii=False)
        cnt.update(tok.encode(text).ids)
# Model-generated samples (JSON lists of {"text": ...}), colon-separated: what the model actually emits.
for ml in filter(None, os.environ.get('ML_SAMPLES', '').split(':')):
    for s in json.load(open(ml)):
        for i in tok.encode(s['text']).ids: cnt[i] += 3
# Public source trees, colon-separated (code, docs).
EXTS = ('.py', '.c', '.cc', '.cpp', '.h', '.hpp', '.m', '.mm', '.metal', '.js', '.ts', '.tsx', '.go', '.rs', '.swift',
        '.java', '.kt', '.md', '.json', '.yaml', '.yml', '.toml', '.sh', '.cmake', '.html', '.css', '.sql')
for root in filter(None, os.environ.get('CORPUS_DIRS', '').split(':')):
    budget = int(os.environ.get('CORPUS_BYTES_PER_DIR', 12_000_000))
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if not d.startswith('.') and d not in ('node_modules', 'build', 'dist', '.venv', '__pycache__', 'third_party', 'vendor')]
        for fn in fns:
            if budget <= 0 or not fn.endswith(EXTS): continue
            try: text = open(os.path.join(dp, fn), encoding='utf-8').read(200_000)
            except Exception: continue
            budget -= len(text); cnt.update(tok.encode(text).ids)
special = sorted(int(k) for k in tok.get_added_tokens_decoder().keys())
order = [i for i, _ in cnt.most_common() if cnt[i] >= 2]
seen = set(); ranked = []
def add(i):
    if i not in seen: seen.add(i); ranked.append(i)
for i in special: add(int(i))
for f in extras:
    ids = [int(l.split()[0]) for l in open(f) if l.strip()][:32768]
    # interleave: the stronger evidence goes first
    for i in ids: add(i)
for i in order: add(i)
open(out, 'w').write('\n'.join(map(str, ranked)) + '\n')
print(f'{len(ranked)} ids ({len(special)} special, {len(order)} from calibration+samples)')
