# -*- coding: utf-8 -*-
"""Congela los grupos de test con W_bf y estrato de dominio. Ejecutar UNA vez."""
import json, hashlib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np, pandas as pd

DATA = Path(__file__).resolve().parent
tr = pd.read_csv(DATA / 'database_train.csv')
te = pd.read_csv(DATA / 'database_test.csv')

VARS = ['d', 'V_inf', 'T_req']
q = tr[VARS].quantile([.05, .95])
lo, hi = tr[VARS].min(), tr[VARS].max()

g = (te.groupby(['B', 'run_id'])
       .agg(d=('d', 'first'), V_inf=('V_inf', 'first'), T_req=('T_req', 'first'),
            W_bf=('W_bf', 'first'), n_designs=('W', 'size'))
       .reset_index())
assert not set(g.run_id) & set(tr.run_id), "fuga: grupos de test presentes en train"

# estrato por CONDICION (basta una variable fuera)
cond = g.groupby('run_id')[VARS].first()
extr = ((cond < lo) | (cond > hi)).any(axis=1)
bnd  = ((cond < q.loc[.05]) | (cond > q.loc[.95])).any(axis=1)
estr = np.where(extr, 'extrapolation', np.where(bnd, 'boundary', 'interpolation'))
smap = dict(zip(cond.index, estr))
g['domain'] = g.run_id.map(smap)
g['disk_loading'] = g['T_req'] / (np.pi * g['d']**2 / 4.0)

out = {
    'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    'purpose': 'held-out test groups for the final cross-architecture comparison',
    'source': 'database_test.csv',
    'sha256_test_csv': hashlib.sha256((DATA/'database_test.csv').read_bytes()).hexdigest(),
    'domain_reference': 'training subset only',
    'train_p5_p95': {c: [float(q.loc[.05, c]), float(q.loc[.95, c])] for c in VARS},
    'train_min_max': {c: [float(lo[c]), float(hi[c])] for c in VARS},
    'n_groups': int(len(g)), 'n_conditions': int(g.run_id.nunique()),
    'balance_B': {int(k): int(v) for k, v in g.B.value_counts().sort_index().items()},
    'balance_domain': {k: int(v) for k, v in g.domain.value_counts().items()},
    'groups': [{'B': int(r.B), 'run_id': int(r.run_id), 'd': float(r.d),
                'V_inf': float(r.V_inf), 'T_req': float(r.T_req),
                'W_bf': float(r.W_bf), 'n_designs': int(r.n_designs),
                'disk_loading': float(r.disk_loading), 'domain': r.domain}
               for r in g.itertuples()]
}
p = DATA / 'test_groups.json'
p.write_text(json.dumps(out, indent=2))

print(f"grupos={out['n_groups']}  condiciones={out['n_conditions']}")
print("por B:", out['balance_B'])
print("por dominio:", out['balance_domain'])
print("sha256:", hashlib.sha256(p.read_bytes()).hexdigest()[:16])
print("->", p)