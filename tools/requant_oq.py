#!/usr/bin/env python3
# Run with the oMLX venv python (needs omlx + mlx). Examples:
#   python tools/requant_oq.py SRC_oQ8e DST 6 imatrix8.npz                   # oQ6 plan
#   EXPERT_BITS=4 EXPERT_DOWN_BITS=6 python tools/requant_oq.py SRC DST 6 imatrix8.npz  # the speed sweet spot (oQ6e4d6)
#   python tools/requant_oq.py SRC DST 4 imatrix8.npz                        # 4-bit (oQ4w) for 32-47 GB Macs
#   RULES='[["hyper_connection",6,64]]' ...   # extra per-tensor rules, first match wins
"""Requantize an MLX oQ8e checkpoint to an oQ-style lower level (imatrix-weighted if an imatrix is given, else round-to-nearest).
usage: requant_oq.py SRC DST LEVEL [IMATRIX.pkl]   (bit plan from omlx.oq.universal_quant_predicate, overridable)"""
import json, os, shutil, struct, sys, time
import mlx.core as mx
from omlx.oq import universal_quant_predicate
src, dst, lvl = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(dst, exist_ok=True)
cfg = json.load(open(f'{src}/config.json'))
q = cfg['quantization']; base = (q['bits'], q['group_size'])
idx = json.load(open(f'{src}/model.safetensors.index.json'))
def cur_spec(p):
    o = q.get(p); return (o['bits'], o['group_size']) if isinstance(o, dict) else base
def target(p, shape):
    if 'ple_embedding' in p or 'vision' in p or p.startswith('mtp'): return None
    m = type('M', (), {'weight': type('W', (), {'shape': shape})(), 'shape': shape})()
    r = universal_quant_predicate(p.replace('language_model.', '', 1), m, cfg, oq_level=lvl)
    # RULES='[["substring", bits, group], ...]': first match wins, before the oQ plan
    for sub, b, g in json.loads(os.environ.get('RULES', '[]')):
        if sub in p: return (int(b), int(g))
    eb = os.environ.get('EXPERT_BITS')
    db = os.environ.get('EXPERT_DOWN_BITS')
    if db and '.switch_mlp.down_proj' in p: return (int(db), 128)
    if eb and '.switch_mlp.' in p: return (int(eb), int(os.environ.get('EXPERT_GROUP', '128')))
    if r is True: return (lvl, 128)
    if isinstance(r, dict): return (r['bits'], r['group_size'])
    return None
# Small chunks keep the peak low enough for a 36 GB Mac; rows quantize independently, so the bytes are the same.
import omlx.oq as _oq
_oq._QUANTIZE_CHUNK_BYTES = 256 << 20
mx.set_cache_limit(0)
imat = None
if len(sys.argv) > 4:
    import types
    import numpy as np
    from omlx.oq import OQImatrixEntry, _lookup_imatrix_importance, _quantize_chunked
    if sys.argv[4].endswith('.npz'):
        z = np.load(sys.argv[4], allow_pickle=False)
        names = {k.rsplit('::', 1)[0] for k in z.files}
        entries = {n: OQImatrixEntry(in_sum2=z[n + '::in_sum2'], counts=z[n + '::counts']) for n in names}
    else:  # imatrix.pkl from an earlier install
        import pickle
        entries = pickle.load(open(sys.argv[4], 'rb'))
    imat = types.SimpleNamespace(entries=entries)
nweighted = 0
overrides = {}; t0 = time.time(); total = 0
for f in sorted(set(idx['weight_map'].values())):
    sp, dp = f'{src}/{f}', f'{dst}/{f}'
    with open(sp, 'rb') as fh:
        n = struct.unpack('<Q', fh.read(8))[0]; hdr = json.loads(fh.read(n))
    plan = {}
    for k, v in hdr.items():
        if k.endswith('.scales'):
            p = k[:-7]; t = target(p, v['shape']); c = cur_spec(p)
            if t and t != c: plan[p] = (c, t)
    if not plan:
        if os.path.exists(dp): os.remove(dp)
        os.link(sp, dp); total += os.path.getsize(sp); print(f'{f}: linked', flush=True); continue
    w = mx.load(sp); out = {}
    for k, a in w.items():
        p = k.rsplit('.', 1)[0]
        if p in plan and k.endswith('.weight'):
            (cb, cg), (tb, tg) = plan[p]
            full = mx.dequantize(a, w[p + '.scales'], w[p + '.biases'], group_size=cg, bits=cb)
            imp = _lookup_imatrix_importance(imat, k, tuple(full.shape), config=cfg, strict=False, report=None) if imat else None
            if imp is not None:
                nw, ns, nb = _quantize_chunked(full, tg, tb, 'affine', imp); nweighted += 1
            else:
                nw, ns, nb = mx.quantize(full, group_size=tg, bits=tb)
            out[k], out[p + '.scales'], out[p + '.biases'] = nw, ns, nb
            mx.eval(nw, ns, nb)
            del full
            overrides[p] = {'group_size': tg, 'bits': tb, 'mode': 'affine'}
        elif p in plan and (k.endswith('.scales') or k.endswith('.biases')):
            continue
        else:
            out[k] = a
    mx.save_safetensors(dp, out, metadata={'format': 'mlx'}); total += os.path.getsize(dp)
    print(f'{f}: {len(plan)} tensors requantized, {time.time()-t0:.0f}s', flush=True)
    del w, out; mx.clear_cache()
for p, o in overrides.items(): q[p] = o
cfg['quantization'] = q; cfg['quantization_config'] = q
json.dump(cfg, open(f'{dst}/config.json', 'w'), indent=2)
idx.setdefault('metadata', {})['total_size'] = total
json.dump(idx, open(f'{dst}/model.safetensors.index.json', 'w'), indent=2)
for f in os.listdir(src):
    if f.endswith('.safetensors') or f in ('config.json', 'model.safetensors.index.json', '.cache', 'oq_imatrix_report.json'): continue
    s = f'{src}/{f}'
    if os.path.isfile(s): shutil.copy2(s, f'{dst}/{f}')
print(f'imatrix-weighted: {nweighted}')
print(f'done: {len(overrides)} overrides, {total/1e9:.1f} GB, {time.time()-t0:.0f}s, MLX peak {mx.get_peak_memory()/1e9:.1f} GB')
