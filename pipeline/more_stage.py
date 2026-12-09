import numpy as np
import pandas as pd
from query_data import HERE, KEYS, WORK, _texts, top_indices, within_query_standardize
from features import build_features
from metrics import query_split
from ranker import fit_ranker, predict_ranker


COUNT = 1200


def preparation(data):
    output = HERE / 'extra_stage_candidates.csv'
    texts_path = HERE / 'extra_stage_passages.csv.gz'
    if output.is_file() and texts_path.is_file():
        return
    lexical, _ = build_features(data, WORK / 'features', workers=6)
    training, _ = query_split(lexical, seed=42)
    queries = np.sort(training.QueryId.unique())
    np.random.default_rng(20261206).shuffle(queries)
    selected = training.QueryId.isin(queries[:COUNT])
    reference, later = training.loc[~selected], training.loc[selected].reset_index(drop=True)
    print(f'First-pass CatBoost: {reference.QueryId.nunique():,} queries; stage-training pool: {later.QueryId.nunique():,}', flush=True)
    model = fit_ranker(reference, threads=6)
    values = predict_ranker(model, later, threads=6)
    shortlist = top_indices(later, values, 20)
    rows = later.iloc[shortlist][KEYS + ['Label', 'bm25f']].reset_index(drop=True)
    rows['Score'] = values[shortlist]
    queries, docs = _texts(data, rows.QueryId.tolist(), rows.DocumentId.tolist(), 'query')
    rows.to_csv(output, index=False)
    rows[KEYS].assign(Query=queries, Passage=docs).to_csv(texts_path, index=False)
    print(f'Prepared {len(rows):,} candidates with predictions from excluded-query CatBoost', flush=True)


def renormalize(raw, qids):
    group = raw.groupby(qids, sort=False)
    summary = [group.transform(method).fillna(0).add_suffix(f'_{method}') for method in ('std', 'max', 'mean')]
    relative = pd.DataFrame({f'{name}_z': within_query_standardize(raw[name].to_numpy(), qids)
                             for name in raw.columns})
    ranks = group.rank(pct=True).add_suffix('_rank')
    return pd.concat([raw.add_suffix('_raw'), relative, ranks, *summary], axis=1)


def extra_training(lexical):
    from ranker import augment_features

    rows = pd.read_csv(HERE / 'extra_stage_candidates.csv')
    neural = pd.read_csv(HERE / 'extra_stage_bge.csv')
    if not rows[KEYS].equals(neural[KEYS]):
        raise ValueError('Additional BGE scores do not match training candidates')
    rows['bge'] = neural.Prediction.to_numpy()
    group = rows.QueryId.to_numpy()
    ordered = renormalize(rows[['Score', 'bm25f', 'bge']], group)
    columns = rows[KEYS].merge(lexical, on=KEYS, how='left', validate='one_to_one', sort=False)
    return rows, pd.concat([ordered, augment_features(columns)], axis=1)
