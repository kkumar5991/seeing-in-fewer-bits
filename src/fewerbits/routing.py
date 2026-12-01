"""RQ2: route a question from nf4 to 16bit when it looks quantization-sensitive.

Setting ("nf4 first, escalate if unsure"): every question is answered at nf4; a router scores it from
what nf4 inference produced (answer confidence, final-token hidden state) plus question metadata,
and the top-scoring fraction b of questions is re-answered at 16bit. Routing a question changes its
score by delta = s_16bit - s_nf4, so routed accuracy at budget b is acc_nf4 + (sum of routed deltas) / n.

Routing is evaluated offline from the saved runs of both precisions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CONF_COLS = ["logprob_mean", "logprob_min", "logprob_sum", "first_token_logprob",
             "first_token_margin", "first_token_entropy", "n_output_tokens"]
META_CAT_COLS = ["dataset", "capability", "first_word"]
META_NUM_COLS = ["question_words", "log_input_tokens"]


def expected_top_sum(scores, values, k: float) -> float:
    """Expected sum of `values` over the k highest-scoring items, with ties broken at random.

    k may be fractional (a randomized policy routes the last item with probability k - floor(k)).
    Constant scores give random routing exactly; no sampling noise.
    """
    scores = np.asarray(scores, dtype=float)
    values = np.asarray(values, dtype=float)
    if k <= 0 or len(scores) == 0:
        return 0.0
    k = min(float(k), len(scores))
    uniq, inv = np.unique(-scores, return_inverse=True)          # groups, highest score first
    sums = np.bincount(inv, weights=values, minlength=len(uniq))
    counts = np.bincount(inv, minlength=len(uniq)).astype(float)
    cum = np.cumsum(counts)
    full = np.searchsorted(cum, k, side="right")                 # groups routed completely
    total = sums[:full].sum()
    taken = cum[full - 1] if full else 0.0
    if full < len(uniq) and k > taken:
        total += (k - taken) * sums[full] / counts[full]
    return float(total)


def routed_accuracy(scores, score_low, delta, budget: float) -> float:
    """Mean score when the top `budget` fraction (by router score) is answered at 16bit."""
    n = len(delta)
    return float(np.mean(score_low) + expected_top_sum(scores, delta, budget * n) / n)


def routing_curve(scores, score_low, delta, budgets) -> np.ndarray:
    return np.array([routed_accuracy(scores, score_low, delta, b) for b in budgets])


def routed_precision_recall(scores, labels, budget: float) -> tuple[float, float]:
    """Expected share of routed questions that are sensitive, and share of sensitive ones routed."""
    labels = np.asarray(labels, dtype=float)
    k = budget * len(labels)
    hit = expected_top_sum(scores, labels, k)
    return (hit / k if k else np.nan), (hit / labels.sum() if labels.sum() else np.nan)


def normalized_area(curve: np.ndarray, random_curve: np.ndarray, oracle_curve: np.ndarray) -> float:
    """Area between the policy and random curves, as a fraction of the oracle's (1 = oracle, 0 = random)."""
    span = np.mean(oracle_curve - random_curve)          # budgets are evenly spaced
    return float(np.mean(curve - random_curve) / span) if span > 0 else np.nan


def bootstrap_budget(policies: dict, score_low, delta, clusters, budgets, n_boot: int = 2000,
                     seed: int = 0) -> dict:
    """Bootstrap over clusters (images) of the routing gain at each budget, for every policy.

    Gain = routed accuracy minus the resample's own always-low accuracy (subtracting the full-set
    baseline instead would fold the baseline's sampling noise into every gain interval). The same
    resamples are used for every policy, so differences between policies are paired.
    Returns {policy: array (n_boot, n_budgets)} of gains.
    """
    score_low = np.asarray(score_low, dtype=float)
    delta = np.asarray(delta, dtype=float)
    codes, _ = pd.factorize(pd.Series(clusters))
    members = [np.flatnonzero(codes == c) for c in range(codes.max() + 1)]
    rng = np.random.default_rng(seed)
    out = {name: np.empty((n_boot, len(budgets))) for name in policies}
    for b in range(n_boot):
        idx = np.concatenate([members[c] for c in rng.integers(0, len(members), len(members))])
        for name, s in policies.items():
            s = np.asarray(s, dtype=float)[idx]
            out[name][b] = routing_curve(s, score_low[idx], delta[idx], budgets) - score_low[idx].mean()
    return out


# ---------------------------------------------------------------- features and models (sklearn)

def add_question_features(df: pd.DataFrame) -> pd.DataFrame:
    """first_word, question_words, log_input_tokens: available before any 16bit inference."""
    words = df.question.fillna("").str.lower().str.findall(r"[a-z0-9']+")
    return df.assign(first_word=words.str[0].fillna(""), question_words=words.str.len(),
                     log_input_tokens=np.log1p(df.n_input_tokens))


def make_router(feature_set: str, model: str, n_hidden: int, params: dict):
    """sklearn pipeline for a feature set ('conf', 'meta', 'hidden', joined with '+') and a model."""
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    parts = []
    sets = feature_set.split("+")
    if "conf" in sets:
        parts.append(("conf", StandardScaler(), CONF_COLS))
    if "meta" in sets:
        parts.append(("meta_cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                                                sparse_output=False), META_CAT_COLS))
        parts.append(("meta_num", StandardScaler(), META_NUM_COLS))
    if "hidden" in sets:
        hidden_cols = [f"h{i}" for i in range(n_hidden)]
        parts.append(("hidden", make_pipeline(StandardScaler(), PCA(params.get("pca", 32), random_state=0)),
                      hidden_cols))
    features = ColumnTransformer(parts)
    if model == "lr":
        clf = LogisticRegression(C=params["C"], class_weight="balanced", max_iter=5000)
    elif model == "gbt":
        clf = HistGradientBoostingClassifier(learning_rate=params["lr"], max_depth=params["depth"],
                                             max_iter=200, min_samples_leaf=20, l2_regularization=1.0,
                                             class_weight="balanced", random_state=0)
    else:
        raise ValueError(f"unknown model {model!r}")
    return make_pipeline(features, clf)


def param_grid(feature_set: str, model: str) -> list[dict]:
    pcas = [16, 64] if "hidden" in feature_set else [None]
    if model == "lr":
        grid = [{"C": c} for c in [0.001, 0.01, 0.1, 1.0, 10.0]]
    else:
        grid = [{"lr": lr, "depth": d} for lr in [0.05, 0.1] for d in [2, 3]]
    return [{**g, **({"pca": p} if p else {})} for g in grid for p in pcas]
