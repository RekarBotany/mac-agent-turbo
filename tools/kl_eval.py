#!/usr/bin/env python3
# Run with the oMLX venv python. First MODEL=reference (writes REF.npz), then each variant with REF.npz.
"""Next-token agreement of a quantized model against an 8-bit reference.
usage: kl_eval.py MODEL_DIR OUT.npz [REF.npz]"""
import json, os, sys, time, glob
OMLX = os.environ.get('OMLX_DIR', os.path.expanduser('~/src/omlx'))  # text source: oMLX code + README
import numpy as np, mlx.core as mx
from omlx.oq import _load_calibration_model
path, out = sys.argv[1], sys.argv[2]; ref = np.load(sys.argv[3]) if len(sys.argv) > 3 else None
cfg = json.load(open(path + '/config.json'))
model, tok = _load_calibration_model(path, cfg)
lm = getattr(model, 'language_model', model)
code = ''.join(open(f).read() for f in sorted(glob.glob(os.path.join(OMLX, 'omlx/api/*.py')))[:6])
prose = open(os.path.join(OMLX, 'README.md')).read()
seqs = []
for text in (code, prose):
    ids = tok.encode(text)
    seqs += [ids[i * 1025:(i + 1) * 1025] for i in range(4)]
K = 64; res = {k: [] for k in ('idx', 'lp', 'tail', 'nll', 'top1')}; t0 = time.time()
kl_all, agree, nll_all = [], [], []
for si, s in enumerate(seqs):
    x = mx.array(s[:-1])[None]
    o = lm(x); logits = o.logits if hasattr(o, 'logits') else o
    lp = logits[0].astype(mx.float32); lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
    tgt = mx.array(s[1:])
    nll = -mx.take_along_axis(lp, tgt[:, None], axis=-1)[:, 0]
    top1 = mx.argmax(lp, axis=-1)
    if ref is None:
        idx = mx.argpartition(-lp, K, axis=-1)[:, :K]; v = mx.take_along_axis(lp, idx, axis=-1)
        tail = 1 - mx.exp(v).sum(-1)
        mx.eval(idx, v, tail, nll, top1)
        for k, a in zip(('idx', 'lp', 'tail', 'nll', 'top1'), (idx, v, tail, nll, top1)): res[k].append(np.array(a))
    else:
        ridx = mx.array(ref['idx'][si]); rlp = mx.array(ref['lp'][si]); rtail = mx.array(ref['tail'][si])
        qlp = mx.take_along_axis(lp, ridx, axis=-1)
        qtail = mx.maximum(1 - mx.exp(qlp).sum(-1), 1e-9)
        kl = (mx.exp(rlp) * (rlp - qlp)).sum(-1) + rtail * (mx.log(mx.maximum(rtail, 1e-9)) - mx.log(qtail))
        mx.eval(kl, nll, top1)
        kl_all.append(np.array(kl)); nll_all.append(np.array(nll)); agree.append(np.array(top1) == ref['top1'][si])
    if ref is None: nll_all.append(res['nll'][-1])
    del o, logits, lp; mx.clear_cache()
nll = np.concatenate(nll_all)
print(f'{path.split("/")[-1]}: {len(nll)} tokens, ppl code {np.exp(np.concatenate(nll_all[:4]).mean()):.4f} prose {np.exp(np.concatenate(nll_all[4:]).mean()):.4f}, {time.time()-t0:.0f}s')
if ref is None:
    np.savez(out, **{k: np.stack(v) for k, v in res.items()})
else:
    kl = np.concatenate(kl_all); ag = np.concatenate(agree)
    for name, sl in (('code', slice(0, 4)), ('prose', slice(4, 8))):
        k = np.concatenate(kl_all[sl]); a = np.concatenate(agree[sl])
        print(f'  {name}: mean KL {k.mean():.5f}  p99 KL {np.percentile(k,99):.4f}  top-1 agreement {a.mean()*100:.2f}%')
