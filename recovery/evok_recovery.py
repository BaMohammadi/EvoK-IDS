import numpy as np
import pandas as pd
import joblib
import json
import hashlib
import xgboost as xgb

from pathlib import Path
from scipy.special import expit, logit
from math import comb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score,
    confusion_matrix
)

p = Path("/kaggle/working/evok_ids_artifacts")
exp10b_artifact_dir = p

# Metadata
meta = json.loads(
    (p/"exp10b_metadata.json").read_text()
)

# Frozen model
exp10b_frozen_model = joblib.load(
    p/"exp10b_frozen_xgboost.joblib"
)

exp10b_frozen_imputer = (
    exp10b_frozen_model.named_steps["imputer"]
)

exp10b_frozen_selector = (
    exp10b_frozen_model.named_steps["selector"]
)

exp10b_frozen_classifier = (
    exp10b_frozen_model.named_steps["classifier"]
)

EXP10B_THRESHOLD = meta["Decision_Threshold"]
EXP10B_ATTACK_WEIGHT = meta["Attack_Weight"]
EXP10B_PROBABILITY_EPS = meta["Probability_Epsilon"]

EXP10B_FROZEN_FINGERPRINT = meta["Model_Fingerprint"]

# Restore partition indices
with np.load(p/"exp10b_partition_indices.npz") as f:
    exp10b_dual_partitions = {
        k: f[k].copy() for k in f.files
    }

with np.load(p/"exp10b_group_identifiers.npz") as f:
    exp10b_dual_groups = f["dual_groups"].copy()
    exp10b_hashes = f["raw_hashes"].copy()

# Restore dataset
dataset = Path(
    "/kaggle/input/datasets/"
    "tharinduyasarathna/aseados-sdn-iot/"
    "ASEADOS_SDN_IoT.csv"
)

exp10b_df = pd.read_csv(dataset)

exp10b_df = exp10b_df[
    exp10b_df["Label"].isin(["Benign", "DDoS"])
].reset_index(drop=True)

exp10b_y = exp10b_df["Label"].map(
    {"Benign": 0, "DDoS": 1}
).astype(np.int8).to_numpy()

EXP10B_EXCLUDED = [
    "Flow ID", "Src IP", "Dst IP",
    "Src Port", "Dst Port", "Protocol",
    "Timestamp", "Label"
]

exp10b_X = (
    exp10b_df.drop(columns=EXP10B_EXCLUDED)
    .apply(pd.to_numeric, errors="coerce")
    .replace([np.inf, -np.inf], np.nan)
)

# Verify exact data identity and ordering
restored_hashes = pd.util.hash_pandas_object(
    exp10b_X, index=False
).to_numpy()

assert np.array_equal(
    restored_hashes, exp10b_hashes
), "Dataset identity mismatch"

assert len(exp10b_y) == len(exp10b_dual_groups)

# Restore feature names
exp10b_imputed_feature_names = (
    exp10b_frozen_imputer.get_feature_names_out(
        exp10b_X.columns
    )
)

exp10b_frozen_feature_names = (
    exp10b_imputed_feature_names[
        exp10b_frozen_selector.get_support()
    ]
)

def exp10b_frozen_transform(X):
    return exp10b_frozen_selector.transform(
        exp10b_frozen_imputer.transform(X)
    )

# Restore knowledge bases
kb_bundle = joblib.load(
    p/"exp10c_frozen_knowledge_bases.joblib"
)

exp10c_final_kbs = kb_bundle["Knowledge_Bases"]
exp10c_kb_manifest = kb_bundle["Manifest"]
exp10c_platt_model = kb_bundle["Platt_Model"]
exp10c_metadata = kb_bundle["Metadata"]

EXP10C_COALITION_BOUND = (
    exp10c_metadata["Coalition_Bound"]
)

EXP10C_ATTACK_WEIGHT = EXP10B_ATTACK_WEIGHT

EXP10C_KB_FINGERPRINT = (
    exp10c_metadata["Knowledge_Base_Fingerprint"]
)

EXP10D_CREDIT_KBS = [
    "Feature-Guided | Top-K",
    "Feature-Guided | Diverse",
    "XAI-Guided | Diverse"
]

aliases = {
    EXP10D_CREDIT_KBS[0]: "FT",
    EXP10D_CREDIT_KBS[1]: "FD",
    EXP10D_CREDIT_KBS[2]: "XD"
}

exp10d_credit_table = pd.read_csv(
    p/"exp10d2_exact_credit_table.csv"
)

exp10d_interval_table = pd.read_csv(
    p/"exp10d2_credit_uncertainty_intervals.csv"
)

print(
    f"R2|Data={len(exp10b_y)}"
    f"|Features={len(exp10b_frozen_feature_names)}"
    f"|KB={len(exp10c_final_kbs)}"
    "|DataHash=PASS"
)

exp10d_feedback_idx = (
    exp10b_dual_partitions["Feedback"]
)

exp10d_X_raw = exp10b_X.iloc[
    exp10d_feedback_idx
]

exp10d_y = exp10b_y[exp10d_feedback_idx]

exp10d_groups = exp10b_dual_groups[
    exp10d_feedback_idx
]

exp10d_X = exp10b_frozen_transform(
    exp10d_X_raw
)

# CPU inference without modifying original booster
booster = (
    exp10b_frozen_classifier.get_booster().copy()
)

booster.set_param({
    "device": "cpu",
    "nthread": 4
})

shap_batches = []
margin_batches = []

for start in range(0, len(exp10d_X), 4096):

    dm = xgb.DMatrix(
        exp10d_X[start:start+4096]
    )

    shap_batches.append(
        booster.predict(
            dm,
            pred_contribs=True,
            approx_contribs=False
        )
    )

    margin_batches.append(
        booster.predict(
            dm, output_margin=True
        )
    )

exp10d_contributions = np.concatenate(
    shap_batches
).astype(np.float64)

exp10d_z = np.concatenate(
    margin_batches
).astype(np.float64)

exp10d_shap = exp10d_contributions[:, :-1]
exp10d_bias = exp10d_contributions[:, -1]

exp10d_p = expit(exp10d_z)

shap_error = np.max(np.abs(
    exp10d_contributions.sum(axis=1)
    - exp10d_z
))

assert shap_error < 1e-4

# Restore rule matrices
exp10d_rule_spaces = {
    "Probability-Guided": exp10d_p.reshape(-1, 1),
    "Feature-Guided": exp10d_X,
    "XAI-Guided": exp10d_shap
}

def exp10c_rule_mask(values, threshold, operator):
    if operator == "<=":
        return values <= threshold
    return values > threshold

def exp10d_build_rule_matrix(rules, spaces):

    columns = []

    for _, rule in rules.iterrows():

        values = spaces[rule["Method"]][
            :, int(rule["Feature_Index"])
        ]

        mask = exp10c_rule_mask(
            values,
            rule["Threshold"],
            rule["Operator"]
        )

        columns.append(
            mask.astype(float)*rule["Delta"]
        )

    return np.column_stack(columns)

exp10d_kb_matrices = {
    name: exp10d_build_rule_matrix(
        rules, exp10d_rule_spaces
    )
    for name, rules in exp10c_final_kbs.items()
}

# Restore dominant group
groups, counts = np.unique(
    exp10d_groups, return_counts=True
)

exp10d_dominant_group = groups[
    np.argmax(counts)
]

exp10d_dominant_mask = (
    exp10d_groups == exp10d_dominant_group
)

assert exp10d_dominant_mask.sum() == 46602

# Restore exact feedback batches
EXP10D4_SEED = 67000
EXP10D4_STEPS = 10
EXP10D4_BOOT = 2000

idx = np.flatnonzero(
    ~exp10d_dominant_mask
)

splitter = StratifiedGroupKFold(
    n_splits=10,
    shuffle=True,
    random_state=EXP10D4_SEED
)

exp10d4_batches = [
    idx[va]
    for _, va in splitter.split(
        exp10d_X[idx],
        exp10d_y[idx],
        exp10d_groups[idx]
    )
]

expected_sizes = [
    1568,1587,1594,1585,1591,
    1587,1594,1583,1591,1570
]

assert [
    len(b) for b in exp10d4_batches
] == expected_sizes

print(
    f"R3|Feedback={len(exp10d_y)}"
    f"|SHAP={exp10d_shap.shape}"
    f"|Error={shap_error:.2e}"
    "|Batches=PASS"
)


from sklearn.metrics import brier_score_loss
import time
def exp10b_evaluate_detector(
    y_true,
    probabilities,
    threshold=EXP10B_THRESHOLD
):

    y_true = np.asarray(y_true)

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    predictions = (
        probabilities >= threshold
    ).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    weights = np.where(
        y_true == 1,
        EXP10B_ATTACK_WEIGHT,
        1.0
    )

    weighted_brier = np.average(
        (y_true - probabilities) ** 2,
        weights=weights
    )

    fpr = fp / max(fp + tn, 1)

    fnr = fn / max(fn + tp, 1)

    detection_cost = (
        fp + EXP10B_ATTACK_WEIGHT * fn
    ) / len(y_true)

    return {

        "Weighted_Brier": weighted_brier,

        "Brier": brier_score_loss(
            y_true,
            probabilities
        ),

        "PR_AUC": average_precision_score(
            y_true,
            probabilities
        ),

        "ROC_AUC": roc_auc_score(
            y_true,
            probabilities
        ),

        "Accuracy": accuracy_score(
            y_true,
            predictions
        ),

        "Balanced_Accuracy":
            balanced_accuracy_score(
                y_true,
                predictions
            ),

        "Precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "F1": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "FPR": fpr,

        "FNR": fnr,

        "Detection_Cost": detection_cost
    }

def exp10b_model_fingerprint(pipeline):

    imputer = pipeline.named_steps["imputer"]

    selector = pipeline.named_steps["selector"]

    classifier = pipeline.named_steps[
        "classifier"
    ]

    booster = classifier.get_booster()

    hasher = hashlib.sha256()

    # XGBoost model parameters and trees

    hasher.update(
        bytes(
            booster.save_raw(
                raw_format="ubj"
            )
        )
    )

    # Imputation statistics

    hasher.update(
        np.asarray(
            imputer.statistics_,
            dtype=np.float64
        ).tobytes()
    )

    # Selected feature mask

    hasher.update(
        selector.get_support().tobytes()
    )

    # Input feature ordering

    hasher.update(
        json.dumps(
            list(imputer.feature_names_in_),
            ensure_ascii=False
        ).encode("utf-8")
    )

    return hasher.hexdigest()

def exp10b_assert_frozen():

    current = exp10b_model_fingerprint(
        exp10b_frozen_model
    )

    assert current == EXP10B_FROZEN_FINGERPRINT, (
        "Frozen base detector has changed!"
    )

    return True

def exp10c_kb_fingerprint(manifest):

    canonical = manifest.sort_values(
        ["Knowledge_Base", "Unit_Index"]
    )

    payload = canonical.to_json(
        orient="records",
        double_precision=15
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()

def exp10c_assert_kb_frozen():

    structural_columns = [
        "Rule_ID",
        "Method",
        "Feature",
        "Feature_Index",
        "Operator",
        "Threshold",
        "Delta"
    ]

    for name, rules in exp10c_final_kbs.items():

        expected = exp10c_kb_manifest[
            exp10c_kb_manifest["Knowledge_Base"]
            == name
        ].reset_index(drop=True)

        current = rules.reset_index(drop=True)

        pd.testing.assert_frame_equal(

            current[structural_columns],

            expected[structural_columns],

            check_dtype=False,

            check_exact=True
        )

    assert exp10c_kb_fingerprint(
        exp10c_kb_manifest
    ) == EXP10C_KB_FINGERPRINT

    return True

EXP10D_CREDIT_SEED = 66000
EXP10D_BOOTSTRAP_REPS = 2000
EXP10D_BOOTSTRAP_BATCH = 64
EXP10D_ALPHA = 0.05
EXP10D_EPSILON = 0.0005
EXP10D_EPSILON_GRID = [
    0.0,
    0.0001,
    0.0005,
    0.001
]
EXP10D_PROBE_CREDIBILITY = 0.5
EXP10D_CREDIT_KBS = [
    "Feature-Guided | Top-K",
    "Feature-Guided | Diverse",
    "XAI-Guided | Diverse"
]

def exp10d_exact_credit(y, z, matrix):

    n, m = matrix.shape

    matrix = (
        EXP10D_PROBE_CREDIBILITY
        * matrix
    )

    base_loss = (y - expit(z)) ** 2

    values = np.empty(
        (1 << m, n),
        dtype=np.float64
    )

    values[0] = 0.0

    for mask in range(1, 1 << m):

        members = [
            i for i in range(m)
            if mask & (1 << i)
        ]

        correction = np.clip(
            matrix[:, members].sum(axis=1),
            -EXP10C_COALITION_BOUND,
            EXP10C_COALITION_BOUND
        )

        p = expit(z + correction)

        values[mask] = (
            base_loss - (y - p) ** 2
        )

    individual = np.column_stack([
        values[1 << i]
        for i in range(m)
    ])

    shapley = np.zeros(
        (n, m),
        dtype=np.float64
    )

    for i in range(m):

        bit = 1 << i

        for mask in range(1 << m):

            if mask & bit:
                continue

            size = mask.bit_count()

            coefficient = (
                1.0 / (
                    m * comb(m - 1, size)
                )
            )

            shapley[:, i] += (

                coefficient

                * (
                    values[mask | bit]
                    - values[mask]
                )
            )

    grand_value = values[-1].copy()

    efficiency_error = np.max(

        np.abs(
            shapley.sum(axis=1)
            - grand_value
        )
    )

    assert efficiency_error < 1e-10

    return {

        "Individual": individual,

        "Shapley": shapley,

        "Grand_Value": grand_value,

        "Coalitions": 1 << m,

        "Efficiency_Error":
            efficiency_error
    }

EXP10D3_ETA = 30.0
EXP10D3_KAPPA = 0.025
EXP10D3_LAMBDA_MIN = 0.75
EXP10D3_LAMBDA_MAX = 0.99
EXP10D3_LAMBDA_FIXED = 0.95
EXP10D3_SUSPEND = 0.40
EXP10D3_ACTIVATE = 0.65
EXP10D3_METHODS = [
    "S05", "S10", "IP", "SP",
    "IU", "SU", "SE"
]

def exp10d3_update(
    alpha, beta, active,
    lower, upper,
    adaptive=False
):
    credibility = alpha / (alpha + beta)

    reward = np.maximum(
        0, lower - EXP10D_EPSILON
    )

    penalty = np.maximum(
        0, -upper - EXP10D_EPSILON
    )

    conflict = (
        credibility * penalty
        + (1 - credibility) * reward
    )

    if adaptive:
        forgetting = (
            EXP10D3_LAMBDA_MAX
            - (
                EXP10D3_LAMBDA_MAX
                - EXP10D3_LAMBDA_MIN
            )
            * np.minimum(
                1, conflict / EXP10D3_KAPPA
            )
        )
    else:
        forgetting = np.full_like(
            alpha, EXP10D3_LAMBDA_FIXED
        )

    new_alpha = (
        1 + forgetting * (alpha - 1)
        + EXP10D3_ETA * reward
    )

    new_beta = (
        1 + forgetting * (beta - 1)
        + EXP10D3_ETA * penalty
    )

    new_credibility = (
        new_alpha / (new_alpha + new_beta)
    )

    new_active = np.where(
        active,
        new_credibility > EXP10D3_SUSPEND,
        new_credibility >= EXP10D3_ACTIVATE
    )

    return {
        "Alpha": new_alpha,
        "Beta": new_beta,
        "Credibility": new_credibility,
        "Active": new_active,
        "Reward": reward,
        "Penalty": penalty,
        "Conflict": conflict,
        "Forgetting": forgetting
    }

EXP10D4_METHODS = [
    "S05", "S10", "IP", "SP",
    "IU", "SU", "SU99", "SG", "SE"
]

def exp10d4_update(state, evidence, method):

    alpha = state["Alpha"]
    beta = state["Beta"]
    active = state["Active"]

    credit = (
        evidence["Individual"]
        if method in ["IP", "IU"]
        else evidence["Shapley"]
    )

    point = credit["Point"]
    lower = credit["Lower"]
    upper = credit["Upper"]

    eps = EXP10D_EPSILON

    if method in ["IP", "SP"]:

        reward = np.maximum(0, point-eps)
        penalty = np.maximum(0, -point-eps)

    elif method == "SG":

        reward = (
            np.maximum(0, point-eps)
            * (lower > eps)
        )

        penalty = (
            np.maximum(0, -point-eps)
            * (upper < -eps)
        )

    else:

        reward = np.maximum(0, lower-eps)
        penalty = np.maximum(0, -upper-eps)

    c = alpha / (alpha+beta)

    conflict = (
        c*penalty + (1-c)*reward
    )

    if method == "SE":

        lam = (
            EXP10D3_LAMBDA_MAX
            - (
                EXP10D3_LAMBDA_MAX
                - EXP10D3_LAMBDA_MIN
            )
            * np.minimum(
                1, conflict/EXP10D3_KAPPA
            )
        )

    else:

        lam = (
            0.99 if method == "SU99"
            else EXP10D3_LAMBDA_FIXED
        )

    a = 1 + lam*(alpha-1) + EXP10D3_ETA*reward
    b = 1 + lam*(beta-1) + EXP10D3_ETA*penalty

    c_new = a/(a+b)

    active_new = np.where(
        active,
        c_new > EXP10D3_SUSPEND,
        c_new >= EXP10D3_ACTIVATE
    )

    return {
        "Alpha": a,
        "Beta": b,
        "Credibility": c_new,
        "Active": active_new
    }

def compact(df, columns, digits=6):

    t = df[columns].copy()

    if "KB" in t:
        t["KB"] = t["KB"].replace(aliases)

    print(t.to_csv(
        index=False,
        float_format=f"%.{digits}f"
    ).strip())

def exp10b_base_probability(X):

    probabilities = (
        exp10b_frozen_model
        .predict_proba(X)[:, 1]
    )

    return np.asarray(
        probabilities,
        dtype=np.float64
    )

def exp10b_base_logit(X):

    probabilities = np.clip(

        exp10b_base_probability(X),

        EXP10B_PROBABILITY_EPS,

        1 - EXP10B_PROBABILITY_EPS
    )

    return logit(probabilities)

def exp10b_base_prediction(X):

    return (

        exp10b_base_probability(X)
        >= EXP10B_THRESHOLD

    ).astype(np.int8)

def exp10d4_credit(batch, kb, seed):

    y = exp10d_y[batch]
    z = exp10d_z[batch]
    matrix = exp10d_kb_matrices[kb][batch]

    result = exp10d_exact_credit(y, z, matrix)

    contributions = np.column_stack([
        result["Individual"],
        result["Shapley"]
    ])

    groups, inv = np.unique(
        exp10d_groups[batch],
        return_inverse=True
    )

    w = np.where(y == 1, 5.0, 1.0)
    g = len(groups)
    m = matrix.shape[1]

    denominator = np.bincount(
        inv, weights=w, minlength=g
    )

    numerator = np.column_stack([
        np.bincount(
            inv,
            weights=w * contributions[:, i],
            minlength=g
        )
        for i in range(2*m)
    ])

    point = numerator.sum(axis=0) / denominator.sum()

    rng = np.random.default_rng(seed)

    counts = rng.poisson(
        1.0, size=(EXP10D4_BOOT, g)
    ).astype(float)

    den = counts @ denominator

    valid = den > 0

    boot = (
        (counts[valid] @ numerator)
        / den[valid, None]
    )

    q = EXP10D_ALPHA / (2*m)

    lower, upper = np.quantile(
        boot, [q, 1-q], axis=0
    )

    return {
        "Individual": {
            "Point": point[:m],
            "Lower": lower[:m],
            "Upper": upper[:m]
        },
        "Shapley": {
            "Point": point[m:],
            "Lower": lower[m:],
            "Upper": upper[m:]
        }
    }
# Restore baseline parameters from the original serialized metadata.
bp = exp10c_metadata["Baseline_Parameters"]
exp10c_global_delta = bp["Global_Delta"]
exp10c_platt_slope = bp["Platt_Slope"]
exp10c_platt_intercept = bp["Platt_Intercept"]
EXP10C_COST_THRESHOLD = bp["Theoretical_Cost_Threshold"]
exp10c_optimal_threshold = bp["Empirical_Cost_Threshold"]
exp10d4_states = joblib.load(p / "exp10d4_states.joblib")
assert len(exp10d4_states) == 27
assert exp10b_assert_frozen()
assert exp10c_assert_kb_frozen()
assert exp10c_metadata["Base_Model_Fingerprint"] == EXP10B_FROZEN_FINGERPRINT
# Compare reconstructed batch summaries against the original saved summaries.
seen = set()
records = []
for t, batch in enumerate(exp10d4_batches):
    gs = set(exp10d_groups[batch])
    assert not seen.intersection(gs)
    seen.update(gs)
    records.append(dict(Step=t+1,N=len(batch),Groups=len(gs),Attack_Rate=exp10d_y[batch].mean()))
exp10d4_batch_summary = pd.DataFrame(records)
pd.testing.assert_frame_equal(exp10d4_batch_summary, pd.read_csv(p / "exp10d4_batches.csv"), check_dtype=False, atol=1e-12)
assert np.array_equal(np.sort(np.concatenate(exp10d4_batches)), np.flatnonzero(~exp10d_dominant_mask))
print("R4|ModelHash=PASS|KBHash=PASS|BatchSummary=PASS|States=27|Ready=85")
