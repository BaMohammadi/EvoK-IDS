"""Verify archived bytes and arithmetic; not an experiment rerun."""
import csv, hashlib, json, math
from pathlib import Path
root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/'results/sha256.json').read_text())
for name,digest in manifest.items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest, name
ref=root/'results/reference'
def rows(name):
    with (ref/name).open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
p={r['Model']:r for r in rows('exp10e_performance.csv')}
assert set(p)=={f'B{i}' for i in range(7)}
for r in rows('exp10e_ablation.csv'):
    gain=float(p[r['Baseline']]['LogLoss'])-float(p[r['Proposed']]['LogLoss'])
    assert math.isclose(gain,float(r['Gain']),abs_tol=1e-12),r
    lo,hi=float(r['Lower']),float(r['Upper'])
    assert lo<=hi
    assert r['Decision']==('Positive' if lo>0 else 'Negative' if hi<0 else 'Unresolved'),r
b=rows('exp10e_batchsummary.csv')
assert sum(int(r['Samples']) for r in b if r['Role']=='Evaluation')==12695
assert sum(r['Role']=='Warmup' for r in b)==2
assert sum(r['Role']=='Evaluation' for r in b)==8
assert len(rows('exp10e_rules.csv'))==8
print(f'PASS: {len(manifest)} archived file hashes; seven contrasts, batch counts and rule count verified.')
print('B1 -> B4 LL gain:',float(p['B1']['LogLoss'])-float(p['B4']['LogLoss']))
print('No model training or independent replication performed.')
