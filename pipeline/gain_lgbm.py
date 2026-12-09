import sys
import numpy as np
from jina_wide import EXPERIMENT, WIDTH
from ranking_features import within_query_standardize


def learn(labeled_rows, learned, candidates, features, variants):
    sys.path.insert(0, str(EXPERIMENT / 'lightgbm_runtime'))
    import lightgbm as lgb

    groups = labeled_rows.groupby('QueryId', sort=False).size()
    targets = labeled_rows.Label.to_numpy(dtype=int)
    weights = WIDTH / labeled_rows.QueryId.map(groups).to_numpy()
    group = candidates.QueryId.to_numpy()
    common = dict(learning_rate=.055, max_depth=5, num_leaves=15, min_data_in_leaf=35, lambda_l2=10,
                  feature_fraction=.85, verbosity=-1, seed=42, num_threads=5, deterministic=True, force_col_wise=True)
    scores = {}
    if 'probability' in variants:
        data = lgb.Dataset(learned, label=targets, weight=weights)
        model = lgb.train(dict(common, objective='multiclass', num_class=4), data, num_boost_round=300)
        gain = model.predict(features, num_threads=5) @ (np.exp2(np.arange(4)) - 1)
        scores['probability'] = within_query_standardize(gain, group)
    if 'lambdarank' in variants:
        data = lgb.Dataset(learned, label=targets, group=groups.to_numpy())
        params = dict(common, objective='lambdarank', lambdarank_truncation_level=11, label_gain=[0, 1, 3, 7])
        model = lgb.train(params, data, num_boost_round=300)
        scores['lambdarank'] = within_query_standardize(model.predict(features, num_threads=5), group)
    return scores
