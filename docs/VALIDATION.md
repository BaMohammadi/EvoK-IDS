# Checkpoint-based computational reproducibility

Validation reported by the researcher on 3 December 2026, using Kaggle cells 227–230. The original notebook environment was retained; replay ran as a separate Python subprocess. The two input SHA-256 checks passed, and seven reference tables were copied to an isolated working directory. The replay script SHA-256 was checked before execution:

`6c72a03bd2ef64d594f9359549596517c00b980148779bd4e53d6f08d297df8a`

Python 3.13.18; direct package versions are recorded in requirements.txt. OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS were set to 4. Original execution environment equivalence and transitive dependencies are not established.

The following is the researcher-supplied consolidated output, not an independently captured execution log:

```text
EVOK_IDS|REPRODUCIBILITY_AUDIT
Table,Rows,MaxAbsError,NumericMatch,TextMatch,Status
exp10e_ablation,7,0,True,True,PASS
exp10e_batchperformance,8,0,True,True,PASS
exp10e_batchsummary,10,0,True,True,PASS
exp10e_evolutionsummary,3,0,True,True,PASS
exp10e_history,248,0,True,True,PASS
exp10e_performance,7,0,True,True,PASS
exp10e_rules,8,0,True,True,PASS

PRIMARY_RESULT
ReferenceGain=0.000785025325
ReproducedGain=0.000785025325

FINAL_STATUS=PASS
END
```

Comparison used atol=1e-6 and rtol=1e-5 with equal_nan=True, matching shapes, columns and nonnumeric fields. Reported maximum finite absolute difference was zero. This does not establish byte-identical CSVs or full pipeline reproducibility. Replay-generated CSVs and execution log were not supplied to the packaging environment. The independent Test partition remains untouched. The packaging environment did not rerun 10E.
