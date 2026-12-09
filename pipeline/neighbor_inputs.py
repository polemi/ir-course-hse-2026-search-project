import pandas as pd
from jina_wide import EXPERIMENT
from candidate_lists import data


def joint_features(part, rows, matrix):
    _, keys, _ = data(part)
    values = pd.read_csv(EXPERIMENT / f'{part}_neighbor_features.csv', float_precision='round_trip')
    columns = [name for name in values if name not in keys]
    matched = rows[keys].merge(values, on=keys, how='left', validate='one_to_one')
    return pd.concat([matrix, matched[columns]], axis=1)
