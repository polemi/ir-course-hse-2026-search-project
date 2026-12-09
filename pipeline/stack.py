import numpy as np
import pandas as pd
from query_data import HERE, KEYS


def join_scores(name, source, short):
    logits = pd.read_csv(HERE / f'{source}_{name}_scores.csv')
    selected = short[KEYS].merge(logits, on=KEYS, how='left', validate='one_to_one', sort=False)
    if not np.isfinite(selected.Prediction).all():
        raise ValueError(f'Incomplete scores for {source} {name}')
    return selected.Prediction.to_numpy()
