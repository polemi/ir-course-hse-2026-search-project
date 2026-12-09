import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from query_data import HERE, KEYS, TOP, load_split, top_indices, within_query_standardize
from ranker import augment_features
from stack import join_scores


def prepare(split, lexical, rerank_size):
    _, pairs = load_split(split)
    base = pairs.Score.to_numpy()
    shortlist = top_indices(pairs, base, TOP if split == 'fit' else rerank_size)
    selected = pairs.iloc[shortlist].reset_index(drop=True)
    if split == 'fit' or rerank_size == TOP:
        selected['bge'] = join_scores(split, 'bge', selected)
    else:
        pieces = [pd.read_csv(HERE / f'bge_{split}{suffix}_scores.csv') for suffix in ('', '_extra44')]
        all_scores = pd.concat(pieces)
        scores = selected[KEYS].merge(all_scores, on=KEYS, how='left', validate='one_to_one', sort=False)
        if not np.isfinite(scores.Prediction).all():
            raise ValueError(f'Incomplete BGE scores for {split}')
        selected['bge'] = scores.Prediction.to_numpy()
    group_ids = selected.QueryId.to_numpy()
    raw = selected[['Score', 'bm25f', 'bge']].copy()
    groups = raw.groupby(group_ids, sort=False)
    summary = []
    for method in ('std', 'max', 'mean'):
        summary.append(groups.transform(method).fillna(0).add_suffix(f'_{method}'))
    relative = pd.DataFrame({f'{name}_z': within_query_standardize(raw[name].to_numpy(), group_ids)
                             for name in raw.columns})
    ranks = groups.rank(pct=True).add_suffix('_rank')
    compact = pd.concat([raw.add_suffix('_raw'), relative, ranks, *summary], axis=1)
    matched = selected[KEYS].merge(lexical, on=KEYS, how='left', validate='one_to_one', sort=False)
    if matched.drop(columns=KEYS).isna().any().any():
        raise ValueError(f'Incomplete text features for {split}')
    wide = pd.concat([compact, augment_features(matched)], axis=1)
    anchor = .35 * relative.Score_z.to_numpy() + .65 * relative.bge_z.to_numpy()
    return pairs, selected, shortlist, anchor, {'compact': compact, 'wide': wide}


def fit(train, rows, model_depth):
    group = rows.QueryId.to_numpy()
    pool = Pool(train, label=rows.Label, group_id=group, thread_count=4)
    model = CatBoostRanker(loss_function='YetiRank', iterations=320, depth=model_depth,
                           learning_rate=.05, l2_leaf_reg=12, random_seed=42,
                           thread_count=4, verbose=False, allow_writing_files=False)
    return model.fit(pool)
