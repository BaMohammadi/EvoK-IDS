# Adapted from original Experiment 10E; original source retained separately.
import hashlib, json, os, shutil
from pathlib import Path
repo = Path(__file__).resolve().parents[1]
source = repo / "artifacts"
manifest = json.loads((source / "replay_sha256.json").read_text())
work = repo / "results" / "replay"
work.mkdir(parents=True, exist_ok=True)
for name, digest in manifest.items():
    if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Input checksum mismatch: {name}")
    shutil.copy2(source / name, work / name)
os.environ["EVOK_REPLAY_DIR"] = str(work)
def verify_replay_inputs():
    for name, digest in manifest.items():
        for folder in (source, work):
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Input checksum mismatch: {name}")

# Original Experiment 10E source; requires upstream notebook state and checkpoints.

# Cell 214 — Initialization

import numpy as np
import pandas as pd
import joblib
import math
import time

from pathlib import Path
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score
)

EXP10E_SEED = 77000
EXP10E_BOUND = 1.5
EXP10E_REG = 0.01
EXP10E_LR = 0.25
EXP10E_EPS = 0.0005
EXP10E_BOOT = 2000
EXP10E_ALPHA = 0.05
EXP10E_WEIGHT_LIMIT = 2.0
EXP10E_THRESHOLD = 1/6

exp10e_start = time.perf_counter()

exp10e_root = Path(
    __import__("os").environ["EVOK_REPLAY_DIR"]
)

exp10e_coaks = joblib.load(
    exp10e_root /
    "exp10d5d4d_checkpoint.joblib"
)

exp10e_y = np.asarray(
    exp10e_coaks["Y"], dtype=int
)

exp10e_z = np.asarray(
    exp10e_coaks["Z"], dtype=float
).reshape(-1)

exp10e_groups = np.asarray(
    exp10e_coaks["Groups"]
)

exp10e_K = np.asarray(
    exp10e_coaks["Matrices"][("XD", "OLD")],
    dtype=float
)

exp10e_rules = (
    exp10e_coaks["KnowledgeBases"][("XD", "OLD")]
)

exp10e_n, exp10e_m = exp10e_K.shape

assert exp10e_n == 15850
assert exp10e_m == 8

assert np.isfinite(exp10e_K).all()
assert np.isfinite(exp10e_z).all()

verify_replay_inputs()

EXP10E_MODELS = [
    "B0", "B1", "B2", "B3",
    "B4", "B5", "B6"
]

print(
    f"Samples={exp10e_n}"
    f"|Rules={exp10e_m}"
    "|Initialization=PASS"
)

# Cell 215 — Prequential Evaluation Protocol

exp10e_batch_source = joblib.load(
    exp10e_root /
    "exp10d5a_checkpoint.joblib"
)["Batches"]

exp10e_original_indices = np.asarray(
    exp10e_coaks["Indices"], dtype=int
)

exp10e_lookup = {
    int(idx): pos
    for pos, idx in enumerate(
        exp10e_original_indices
    )
}

exp10e_batches = [
    np.array([
        exp10e_lookup[int(idx)]
        for idx in batch
    ], dtype=int)
    for batch in exp10e_batch_source
]

assert len(exp10e_batches) == 10

combined = np.concatenate(exp10e_batches)

assert len(combined) == exp10e_n
assert len(np.unique(combined)) == exp10e_n

seen = set()

rows = []

for t, batch in enumerate(exp10e_batches):

    g = set(exp10e_groups[batch])

    assert not seen.intersection(g)

    seen.update(g)

    rows.append({
        "Batch": t,
        "Samples": len(batch),
        "Groups": len(g),
        "AttackRate": exp10e_y[batch].mean(),
        "Role": "Warmup" if t < 2 else "Evaluation"
    })

exp10e_batch_summary = pd.DataFrame(rows)

EXP10E_WARMUP = 2

print("PrequentialProtocol=PASS")

# Cell 216 — Prediction and Calibration

def exp10e_loss(y, z):

    return np.logaddexp(0.0, z)-y*z


def exp10e_predict(z, K, w):

    correction = np.clip(
        K @ w,
        -EXP10E_BOUND,
        EXP10E_BOUND
    )

    return z + correction


def exp10e_fit_calibrator(idx):

    model = LogisticRegression(
        C=10.0,
        max_iter=2000,
        solver="lbfgs"
    )

    model.fit(
        exp10e_z[idx].reshape(-1, 1),
        exp10e_y[idx]
    )

    return model


def exp10e_calibrate(model, idx):

    return model.decision_function(
        exp10e_z[idx].reshape(-1, 1)
    )


def exp10e_metrics(y, z):

    p = expit(z)

    pred = p >= EXP10E_THRESHOLD

    fp = np.sum((pred == 1) & (y == 0))
    fn = np.sum((pred == 0) & (y == 1))

    return {
        "LogLoss": exp10e_loss(y, z).mean(),
        "Brier": np.mean((p-y)**2),
        "PR_AUC": average_precision_score(y, p),
        "ROC_AUC": roc_auc_score(y, p),
        "FPR": fp/np.sum(y == 0),
        "FNR": fn/np.sum(y == 1),
        "DetectionCost": (fp+5*fn)/len(y)
    }

# Cell 217 — Signed Weight Optimization

def exp10e_fit_signed(y, z, K):

    m = K.shape[1]

    def objective(w):

        raw = K @ w

        corrected = z + np.clip(
            raw,
            -EXP10E_BOUND,
            EXP10E_BOUND
        )

        loss = (
            exp10e_loss(y, corrected).mean()
            + 0.5*EXP10E_REG*np.dot(w, w)
        )

        active = (
            np.abs(raw) < EXP10E_BOUND
        )

        gradient = (
            K.T @ (
                (expit(corrected)-y)*active
            )/len(y)
            + EXP10E_REG*w
        )

        return loss, gradient

    results = []

    for initial in [
        np.zeros(m),
        np.full(m, 0.5),
        np.full(m, -0.5)
    ]:

        result = minimize(
            objective,
            initial,
            jac=True,
            method="L-BFGS-B",
            bounds=[
                (-EXP10E_WEIGHT_LIMIT,
                 EXP10E_WEIGHT_LIMIT)
            ]*m,
            options={
                "maxiter": 400,
                "ftol": 1e-10
            }
        )

        if np.isfinite(result.fun):
            results.append(result)

    assert results

    best = min(results, key=lambda r: r.fun)

    return best.x, bool(best.success)

# Cell 218 — Directional Credit Assignment

EXP10E_PROBE = 0.25

def exp10e_directional_credit(y, z, K, w):

    n, m = K.shape

    base_raw = K @ w

    base_z = z + np.clip(
        base_raw,
        -EXP10E_BOUND,
        EXP10E_BOUND
    )

    base_loss = exp10e_loss(y, base_z)

    individual = np.zeros((n, m))

    coalitional = np.zeros((n, m))

    count = 1 << m

    weights = [
        1/(m*math.comb(m-1, s))
        for s in range(m)
    ]

    for direction in [1, -1]:

        proposed = np.clip(
            w + direction*EXP10E_PROBE,
            -EXP10E_WEIGHT_LIMIT,
            EXP10E_WEIGHT_LIMIT
        )

        increments = K*(proposed-w)

        values = np.zeros((count, n))

        for mask in range(1, count):

            selected = [
                j for j in range(m)
                if mask & (1 << j)
            ]

            corrected = z + np.clip(
                base_raw
                + increments[:, selected].sum(axis=1),
                -EXP10E_BOUND,
                EXP10E_BOUND
            )

            values[mask] = (
                base_loss
                - exp10e_loss(y, corrected)
            )

        phi = np.zeros((n, m))

        for j in range(m):

            bit = 1 << j

            individual[:, j] += (
                direction*values[bit]
            )

            for mask in range(count):

                if mask & bit:
                    continue

                phi[:, j] += (
                    weights[mask.bit_count()]
                    * (
                        values[mask | bit]
                        - values[mask]
                    )
                )

        assert np.max(np.abs(
            phi.sum(axis=1)-values[-1]
        )) < 1e-10

        coalitional += direction*phi

    return individual, coalitional

# Cell 219 — Uncertainty-Aware Update

def exp10e_credit_interval(
    evidence, groups, seed
):

    _, inverse = np.unique(
        groups,
        return_inverse=True
    )

    G = inverse.max()+1
    m = evidence.shape[1]

    counts = np.bincount(inverse)

    sums = np.zeros((G, m))

    np.add.at(sums, inverse, evidence)

    rng = np.random.default_rng(seed)

    boot = np.empty((EXP10E_BOOT, m))

    for start in range(0, EXP10E_BOOT, 64):

        end = min(start+64, EXP10E_BOOT)

        W = rng.poisson(
            1.0,
            size=(end-start, G)
        ).astype(float)

        den = W @ counts

        assert np.all(den > 0)

        boot[start:end] = (
            (W @ sums)/den[:, None]
        )

    alpha = EXP10E_ALPHA/m

    return np.quantile(
        boot,
        [alpha/2, 1-alpha/2],
        axis=0
    )


def exp10e_update(w, evidence, groups, mode, seed):

    point = evidence.mean(axis=0)

    if mode == "B6":

        lower, upper = exp10e_credit_interval(
            evidence, groups, seed
        )

        reward = np.maximum(
            lower-EXP10E_EPS, 0
        )

        penalty = np.maximum(
            -upper-EXP10E_EPS, 0
        )

        signal = reward-penalty

    else:

        signal = (
            np.sign(point)
            * np.maximum(
                np.abs(point)-EXP10E_EPS,
                0
            )
        )

    step = EXP10E_LR*np.tanh(
        signal/0.005
    )

    new_w = np.clip(
        w+step,
        -EXP10E_WEIGHT_LIMIT,
        EXP10E_WEIGHT_LIMIT
    )

    return new_w, point, step

# Cell 220 — Prequential Execution

exp10e_predictions = {
    model: [] for model in EXP10E_MODELS
}

exp10e_weights = {
    model: np.zeros(exp10e_m)
    for model in ["B4", "B5", "B6"]
}

exp10e_history = []
exp10e_eval_indices = []

for t in range(
    EXP10E_WARMUP,
    len(exp10e_batches)
):

    train = np.concatenate(
        exp10e_batches[:t]
    )

    current = exp10e_batches[t]

    assert not np.intersect1d(
        exp10e_groups[train],
        exp10e_groups[current]
    ).size

    calibrator = exp10e_fit_calibrator(train)

    z_train = exp10e_calibrate(
        calibrator, train
    )

    z_current = exp10e_calibrate(
        calibrator, current
    )

    K_train = exp10e_K[train]
    K_current = exp10e_K[current]

    w_opt, success = exp10e_fit_signed(
        exp10e_y[train],
        z_train,
        K_train
    )

    outputs = {
        "B0": exp10e_z[current],
        "B1": z_current,
        "B2": exp10e_predict(
            z_current,
            K_current,
            np.full(exp10e_m, 0.5)
        ),
        "B3": exp10e_predict(
            z_current,
            K_current,
            w_opt
        )
    }

    for model in ["B4", "B5", "B6"]:

        outputs[model] = exp10e_predict(
            z_current,
            K_current,
            exp10e_weights[model]
        )

    for model, prediction in outputs.items():

        exp10e_predictions[model].append(
            prediction.copy()
        )

    exp10e_eval_indices.append(current)

    # Feedback becomes available after prediction.

    y_current = exp10e_y[current]
    g_current = exp10e_groups[current]

    for model in EXP10E_MODELS:

        exp10e_history.append({
            "Batch": t,
            "Model": model,
            "Samples": len(current),
            "LogLoss": exp10e_loss(
                y_current,
                outputs[model]
            ).mean(),
            "OptimizationSuccess":
                success if model == "B3" else True
        })

    for model in ["B4", "B5", "B6"]:

        old_w = exp10e_weights[model].copy()

        individual, coalitional = (
            exp10e_directional_credit(
                y_current,
                z_current,
                K_current,
                old_w
            )
        )

        evidence = (
            individual if model == "B4"
            else coalitional
        )

        new_w, point, step = exp10e_update(
            old_w,
            evidence,
            g_current,
            model,
            EXP10E_SEED+t
        )

        exp10e_weights[model] = new_w

        for j in range(exp10e_m):

            exp10e_history.append({
                "Batch": t,
                "Model": model,
                "Rule": j,
                "WeightBefore": old_w[j],
                "WeightAfter": new_w[j],
                "Credit": point[j],
                "Step": step[j]
            })

exp10e_history = pd.DataFrame(
    exp10e_history
)

exp10e_eval_indices = np.concatenate(
    exp10e_eval_indices
)

exp10e_predictions = {
    model: np.concatenate(values)
    for model, values in exp10e_predictions.items()
}

print("PrequentialExecution=PASS")

# Cell 221 — Performance Evaluation

exp10e_eval_y = exp10e_y[
    exp10e_eval_indices
]

exp10e_eval_groups = exp10e_groups[
    exp10e_eval_indices
]

rows = []

for model in EXP10E_MODELS:

    prediction = exp10e_predictions[model]

    assert len(prediction) == len(exp10e_eval_y)

    rows.append({
        "Model": model,
        **exp10e_metrics(
            exp10e_eval_y,
            prediction
        )
    })

exp10e_performance = pd.DataFrame(rows)

exp10e_losses = {
    model: exp10e_loss(
        exp10e_eval_y,
        prediction
    )
    for model, prediction in
    exp10e_predictions.items()
}

# Cell 222 — Primary Statistical Evaluation

exp10e_pairs = [
    ("B0", "B1", "Calibration"),
    ("B1", "B3", "SignedOptimization"),
    ("B1", "B4", "IndividualEvolution"),
    ("B4", "B5", "CoalitionalCredit"),
    ("B5", "B6", "Uncertainty"),
    ("B1", "B6", "OverallEvolution"),
    ("B3", "B6", "VersusOptimization")
]

A = np.column_stack([
    exp10e_losses[base]
    - exp10e_losses[proposed]
    for base, proposed, _ in exp10e_pairs
])

_, inverse = np.unique(
    exp10e_eval_groups,
    return_inverse=True
)

G = inverse.max()+1

counts = np.bincount(inverse)

sums = np.zeros(
    (G, len(exp10e_pairs))
)

np.add.at(sums, inverse, A)

rng = np.random.default_rng(
    EXP10E_SEED+100
)

boot = np.empty(
    (10000, len(exp10e_pairs))
)

for start in range(0, 10000, 64):

    end = min(start+64, 10000)

    W = rng.poisson(
        1.0,
        size=(end-start, G)
    ).astype(float)

    den = W @ counts

    assert np.all(den > 0)

    boot[start:end] = (
        (W @ sums)/den[:, None]
    )

alpha = 0.05/len(exp10e_pairs)

rows = []

for j, (base, proposed, name) in enumerate(
    exp10e_pairs
):

    lower, upper = np.quantile(
        boot[:, j],
        [alpha/2, 1-alpha/2]
    )

    rows.append({
        "Contrast": name,
        "Baseline": base,
        "Proposed": proposed,
        "Gain": A[:, j].mean(),
        "Lower": lower,
        "Upper": upper,
        "Decision": (
            "Positive" if lower > 0
            else "Negative" if upper < 0
            else "Unresolved"
        )
    })

exp10e_ablation = pd.DataFrame(rows)

# Cell 223 — Evolution Diagnostics

rows = []

for model in ["B4", "B5", "B6"]:

    data = exp10e_history.loc[
        (exp10e_history.Model == model)
        &
        exp10e_history.Rule.notna()
    ]

    w = exp10e_weights[model]

    rows.append({
        "Model": model,
        "UpdateRate":
            np.mean(np.abs(data.Step) > 1e-8),
        "MeanAbsStep":
            np.abs(data.Step).mean(),
        "FinalMeanAbsWeight":
            np.abs(w).mean(),
        "PositiveWeights":
            int((w > 1e-6).sum()),
        "NegativeWeights":
            int((w < -1e-6).sum()),
        "ZeroWeights":
            int((np.abs(w) <= 1e-6).sum())
    })

exp10e_evolution_summary = pd.DataFrame(rows)

data = exp10e_history.loc[
    exp10e_history.LogLoss.notna()
]

exp10e_batch_performance = data.pivot(
    index="Batch",
    columns="Model",
    values="LogLoss"
).reset_index()

exp10e_b3_success = data.loc[
    data.Model == "B3",
    "OptimizationSuccess"
].mean()

# Cell 224 — Save Checkpoint

exp10e_results = {
    "Performance": exp10e_performance,
    "Ablation": exp10e_ablation,
    "EvolutionSummary": exp10e_evolution_summary,
    "BatchPerformance": exp10e_batch_performance,
    "BatchSummary": exp10e_batch_summary,
    "History": exp10e_history,
    "Predictions": exp10e_predictions,
    "FinalWeights": exp10e_weights,
    "BootstrapSamples": boot,
    "EvaluationIndices": exp10e_eval_indices,
    "Batches": exp10e_batches,
    "Y": exp10e_eval_y,
    "Groups": exp10e_eval_groups,
    "Rules": exp10e_rules
}

for name, obj in exp10e_results.items():

    if isinstance(obj, pd.DataFrame):

        obj.to_csv(
            exp10e_root /
            f"exp10e_{name.lower()}.csv",
            index=False
        )

exp10e_path = (
    exp10e_root /
    "exp10e_checkpoint.joblib"
)

joblib.dump(
    exp10e_results,
    exp10e_path,
    compress=3
)

assert exp10e_path.is_file()

verify_replay_inputs()

# Cell 225 — Consolidated Output

def compact(name, df):

    print("\n"+name)

    print(
        df.to_csv(
            index=False,
            float_format="%.6f"
        ).strip()
    )

print(
    "EXP10E|CPU"
    "|CALIBRATION_DECOUPLED_EVOLUTION"
)

compact(
    "PERFORMANCE",
    exp10e_performance
)

compact(
    "PRIMARY_ABLATION_ADJUSTED",
    exp10e_ablation
)

compact(
    "EVOLUTION_SUMMARY",
    exp10e_evolution_summary
)

compact(
    "BATCH_LOGLOSS",
    exp10e_batch_performance
)

print(
    f"\nEvaluationSamples={len(exp10e_eval_y)}"
    f"|AttackRate={exp10e_eval_y.mean():.6f}"
    f"|B3OptimizationSuccess={exp10e_b3_success:.4f}"
)

print(
    f"CheckpointMB="
    f"{exp10e_path.stat().st_size/2**20:.3f}"
    f"|Runtime="
    f"{time.perf_counter()-exp10e_start:.2f}s"
)

print(
    "ReplayInputIntegrity=PASS"
    "|Prequential=True"
    "|BaseRetraining=False"
    "|Scope=ArchivedFeedbackReplay"
    "|Checkpoint=Saved"
)

print("END")