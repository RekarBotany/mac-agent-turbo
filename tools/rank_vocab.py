#!/usr/bin/env python3
"""Rank the tokens of a model by how often they appear in a text corpus.

The output (one token id per line, most frequent first) is the input of add_draft_head.py.
Use text that looks like what you will generate: source code for a coding assistant, prose for chat.

usage: rank_vocab.py <llama-tokenize binary> <model.gguf> <corpus.txt> <out_ids.txt>
"""
import collections
import subprocess
import sys
import tempfile
from pathlib import Path

tok_bin, model, corpus, out = sys.argv[1:5]

counts = collections.Counter()
text = Path(corpus).read_text(errors="ignore")
chunk = 2_000_000  # characters per llama-tokenize call
for i in range(0, len(text), chunk):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(text[i:i + chunk])
        path = f.name
    res = subprocess.run([tok_bin, "-m", model, "-f", path, "--ids", "--log-disable", "--no-bos"],
                         capture_output=True, text=True, check=True)
    Path(path).unlink()
    ids = res.stdout.strip().strip("[]")
    counts.update(int(x) for x in ids.split(",") if x.strip())
    print(f"{min(i + chunk, len(text))}/{len(text)} chars, {sum(counts.values())} tokens", file=sys.stderr)

ranked = [t for t, _ in counts.most_common()]
Path(out).write_text("\n".join(map(str, ranked)) + "\n")

total = sum(counts.values())
for k in (8192, 16384, 32768):
    cov = sum(c for _, c in counts.most_common(k)) / total
    print(f"top {k}: {100 * cov:.3f}% of corpus tokens", file=sys.stderr)
