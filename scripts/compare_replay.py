"""Compare all seven final-experiment tables; fail closed on mismatch."""
from pathlib import Path
import numpy as np
import pandas as pd
root = Path(__file__).resolve().parents[1]
ref, rep = root/'results/reference', root/'results/replay'
names = ['ablation','batchperformance','batchsummary','evolutionsummary','history','performance','rules']
records = []
for name in names:
    try:
        filename = f'exp10e_{name}.csv'
        a, b = pd.read_csv(ref/filename), pd.read_csv(rep/filename)
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            raise ValueError('Shape or column mismatch')
        numeric = a.select_dtypes(include='number').columns.tolist()
        other = [c for c in a.columns if c not in numeric]
        av, bv = a[numeric].to_numpy(float), b[numeric].to_numpy(float)
        with np.errstate(invalid='ignore'):
            diff = np.abs(av-bv)
        finite = diff[np.isfinite(diff)]
        nm = np.allclose(av,bv,atol=1e-6,rtol=1e-5,equal_nan=True)
        tm = a[other].equals(b[other])
        records.append(dict(Table=name,Rows=len(a),MaxAbsError=float(finite.max()) if finite.size else 0.,NumericMatch=nm,TextMatch=tm,Status='PASS' if nm and tm else 'MISMATCH'))
    except Exception as e:
        records.append(dict(Table=name,Status='ERROR',Detail=str(e)))
audit = pd.DataFrame(records)
audit.to_csv(root/'reproducibility_audit.csv',index=False)
print(audit.to_csv(index=False).strip())
passed = len(audit)==7 and audit.Status.eq('PASS').all()
print('FINAL_STATUS='+('PASS' if passed else 'REVIEW_REQUIRED'))
raise SystemExit(0 if passed else 1)
