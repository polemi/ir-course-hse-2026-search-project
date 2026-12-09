import numpy as np


def query_split(frame, seed=42, valid_fraction=0.2):
    queries = np.sort(frame['QueryId'].unique())
    if len(queries) < 2 or not 0 < valid_fraction < 1:
        raise ValueError('At least two queries and a validation fraction between 0 and 1 are required')
    np.random.default_rng(seed).shuffle(queries)
    n_valid = min(len(queries) - 1, max(1, int(len(queries) * valid_fraction)))
    valid = frame['QueryId'].isin(queries[:n_valid])
    return frame.loc[~valid].reset_index(drop=True), frame.loc[valid].reset_index(drop=True)
