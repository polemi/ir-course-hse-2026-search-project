import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from jina_wide import WIDTH
from ranking_features import within_query_standardize


PROBABILITIES = {'plain': (4, 0.), 'shallow': (3, 0.), 'deep': (5, 0.),
                 'discounted': (4, .60), 'discounted_deep': (5, .60)}


def ideal_gain(pairs):
    ordered = pairs[['QueryId', 'Label']].sort_values(['QueryId', 'Label'], ascending=[True, False])
    rank = ordered.groupby('QueryId', sort=False).cumcount().to_numpy()
    terms = np.where(rank < 10, (np.exp2(ordered.Label.to_numpy()) - 1) / np.log2(rank + 2), 0.)
    return pd.Series(terms).groupby(ordered.QueryId.to_numpy(), sort=False).sum().clip(lower=1.)


def model_gains(fit_rows, fit_matrix, pairs, test_rows, test_matrix, variants, seed=42):
    size = fit_rows.groupby('QueryId').Label.transform('size')
    ideal = fit_rows.QueryId.map(ideal_gain(pairs)).to_numpy()
    target_groups = test_rows.QueryId.to_numpy()
    group_weights = WIDTH / size
    outputs = {}
    for name in variants:
        depth, power = PROBABILITIES[name]
        weights = group_weights / np.power(ideal, power)
        weights *= group_weights.mean() / weights.mean()
        model = CatBoostClassifier(loss_function='MultiClass', iterations=350, depth=depth, learning_rate=.055,
                                   l2_leaf_reg=12, random_seed=seed, thread_count=5, verbose=False,
                                   allow_writing_files=False)
        model.fit(fit_matrix, fit_rows.Label, sample_weight=weights)
        raw = model.predict_proba(test_matrix) @ (np.exp2(model.classes_) - 1)
        outputs[name] = within_query_standardize(raw, target_groups)
    return outputs
