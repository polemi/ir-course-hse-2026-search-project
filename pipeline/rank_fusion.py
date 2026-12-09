import numpy as np
from ranking_features import fuse_scores
from wide_context import continuous_anchor, top_indices


def rerank(block, baseline, prediction, fit_width, width, weight):
    pairs, scores, *_ = block
    continuous = continuous_anchor(block, baseline)
    fitted = top_indices(pairs, scores, fit_width)
    selected = top_indices(pairs, continuous, width)
    values = np.full(len(pairs), np.nan)
    values[fitted] = prediction
    return fuse_scores(pairs, continuous, selected, values[selected], weight)
