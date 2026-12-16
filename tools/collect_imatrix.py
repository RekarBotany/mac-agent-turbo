#!/usr/bin/env python3
# Collect an activation importance matrix with oMLX calibration data. Run with the oMLX venv python.
#   python tools/collect_imatrix.py MODEL_DIR imatrix.pkl
import json, pickle, sys, time
from omlx.oq import _collect_imatrix
src, out = sys.argv[1], sys.argv[2]
cfg = json.load(open(src + '/config.json')); t0 = time.time()
entries, info = _collect_imatrix(src, cfg)
print('entries', len(entries), 'time', round(time.time() - t0), 's')
print('info', {k: v for k, v in info.items() if not isinstance(v, (list, dict))})
ks = sorted(entries); print(ks[:3], ks[-3:])
pickle.dump(entries, open(out, 'wb'))
