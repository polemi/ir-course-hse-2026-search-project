import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool


_METADATA = {"queryid", "documentid", "objectid", "label"}


_QUERY_SCORES = (
    "bm25f", "stem_bm25f", "bm25_title", "bm25_body", "bm25_url",
    "idf_coverage_all", "exact_coverage_title", "exact_coverage_body",
    "minspan_body", "lm_body", "tf_cos_title", "tf_cos_body",
)


def augment_features(frame: pd.DataFrame, mode: str = "query") -> pd.DataFrame:
    if mode not in {"raw", "query"}:
        raise ValueError(f"Unknown feature mode: {mode}")
    columns = [
        name for name in frame.select_dtypes(include=["number", "bool"])
        if name.lower().replace("_", "") not in _METADATA
    ]
    if not columns:
        raise ValueError("No numeric ranking features")
    values = frame.loc[:, columns].to_numpy(dtype=np.float32, copy=True, na_value=np.nan)
    values[~np.isfinite(values)] = np.nan
    features = pd.DataFrame(values, index=frame.index, columns=columns, copy=False)
    if mode == "raw":
        return features

    selected = [name for name in _QUERY_SCORES if name in features]
    if not selected:
        return features

    scores = features.loc[:, selected]
    groups = scores.groupby(frame["QueryId"].to_numpy(copy=False), sort=False)
    ranks = groups.rank(method="average", pct=True).astype(np.float32)
    low = groups.transform("min")
    span = groups.transform("max") - low
    scaled = (scores - low) / span.mask(span == 0, np.float32(1))
    return pd.concat([
        features,
        ranks.add_suffix("__query_rank"),
        scaled.add_suffix("__query_minmax"),
    ], axis=1, copy=False)


def fit_ranker(
    train: pd.DataFrame,
    mode: str = "query",
    iterations: int = 750,
    learning_rate: float = 0.06,
    depth: int = 6,
    seed: int = 42,
    threads: int = 8,
    loss: str = "YetiRank",
    *,
    l2_leaf_reg: float = 10,
    border_count: int = 64,
    verbose: int | bool = False,
) -> CatBoostRanker:
    if not train["QueryId"].is_monotonic_increasing:
        train = train.sort_values("QueryId", kind="stable")
    pool = Pool(
        augment_features(train, mode),
        label=train["Label"].to_numpy(copy=False),
        group_id=train["QueryId"].to_numpy(copy=False),
        thread_count=threads,
    )
    model = CatBoostRanker(
        loss_function=loss,
        iterations=iterations,
        learning_rate=learning_rate,
        depth=depth,
        l2_leaf_reg=l2_leaf_reg,
        border_count=border_count,
        random_seed=seed,
        thread_count=threads,
        task_type="CPU",
        allow_writing_files=False,
    )
    model.fit(pool, verbose=verbose)
    return model


def predict_ranker(
    model: CatBoostRanker,
    frame: pd.DataFrame,
    mode: str = "query",
    threads: int = 8,
) -> np.ndarray:
    features = augment_features(frame, mode)
    expected = model.feature_names_
    if features.columns.tolist() != expected:
        features = features.loc[:, expected]
    return np.asarray(model.predict(features, thread_count=threads), dtype=np.float64)
