#!/usr/bin/env python3
"""Copy a (possibly split) qwen4exp GGUF into one file and add a pruned MTP draft head:
  blk.<n_layer>.nextn.draft_vocab       I32  [K]        token ids, one per row
  blk.<n_layer>.nextn.shared_head_head  Q8_0 [n_embd,K] the output.weight rows of those ids
The patched llama.cpp then computes MTP draft logits for K tokens instead of the full vocab.
Lossless: the target model still verifies every drafted token.

usage: add_draft_head.py <ids.txt> <K> <first-split.gguf> [<more splits> ...] <out.gguf>
ids.txt holds token ids, most frequent first (one per line).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__import__("os").environ.get("LLAMA_CPP_DIR", Path.home() / "src/llama.cpp")) / "gguf-py"))
import numpy as np
import gguf

ids_path, K = sys.argv[1], int(sys.argv[2])
ins, out = sys.argv[3:-1], sys.argv[-1]
readers = [gguf.GGUFReader(p) for p in ins]
r0 = readers[0]
arch = r0.fields["general.architecture"].contents()
n_layer = int(r0.fields[f"{arch}.block_count"].contents())  # includes the MTP block
nextn = int(r0.fields[f"{arch}.nextn_predict_layers"].contents())
il = n_layer - nextn

tt = r0.fields["tokenizer.ggml.token_type"].contents()
special = [i for i, t in enumerate(tt) if t in (3, 4)]
ranked = [int(x) for x in open(ids_path).read().split()]
keep = list(dict.fromkeys(special))
for i in ranked:
    if len(keep) >= K:
        break
    if i not in keep:
        keep.append(i)
keep = np.array(sorted(keep), dtype=np.int32)
print(f"draft vocab: {len(keep)} ids ({len(special)} special), MTP block index {il}", flush=True)

tensors = [t for r in readers for t in r.tensors]
out_w = next(t for t in tensors if t.name == "output.weight")
assert out_w.tensor_type == gguf.GGMLQuantizationType.Q8_0, out_w.tensor_type
head = np.ascontiguousarray(out_w.data[keep])  # [K, row_bytes]

w = gguf.GGUFWriter(out, arch=arch)
for f in r0.fields.values():
    if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF.") or f.name.startswith("split."):
        continue
    vt = f.types[0]
    st = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    w.add_key_value(f.name, f.contents(), vt, sub_type=st)

for t in tensors:
    w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
w.add_tensor_info(f"blk.{il}.nextn.draft_vocab.weight", keep.shape, keep.dtype, keep.nbytes, gguf.GGMLQuantizationType.I32)
w.add_tensor_info(f"blk.{il}.nextn.shared_head_head.weight", head.shape, head.dtype, head.nbytes, gguf.GGMLQuantizationType.Q8_0)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_ti_data_to_file()
for t in tensors:
    w.write_tensor_data(t.data, tensor_endianess=r0.endianess)
w.write_tensor_data(keep)
w.write_tensor_data(head)
w.close()
print("done", out)
