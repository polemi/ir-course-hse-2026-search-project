import numpy as np
import pandas as pd
from jina_wide import EXPERIMENT, WIDTH
from jina_blend import CACHE, HERE, RUN
from ranking_features import TEXT_COLUMNS, align, fuse_scores
from wide_context import continuous_anchor, top_indices


def build(part, block, lexical, use_wide_jina, use_nemotron=False, width=WIDTH):
    pairs, scores, _, short_rows, _, forward, reverse, _, keys = block
    selected = top_indices(pairs, scores, width)
    rows = pairs.iloc[selected].reset_index(drop=True)
    if part == 'fresh':
        bge = align(rows, HERE / 'fresh38_bge.csv', keys)
        local = align(rows, HERE / 'fresh20_adapted_bge.csv', keys, allow_missing=True)
    elif part == 'reserve':
        bge = align(rows, CACHE / 'reserve_bge.csv', keys, 'original')
        local = align(rows, CACHE / 'reserve_bge.csv', keys, 'adapted', allow_missing=True)
    else:
        bge = align(rows, RUN / 'bge_test.csv', ['ObjectId'])
        local = align(rows, RUN / 'adapted_test.csv', ['ObjectId'], allow_missing=True)
    jina = short_rows[keys].assign(forward=forward, reverse=reverse)
    jina = rows[keys].merge(jina, on=keys, how='left', sort=False, validate='one_to_one')
    neural_shortlist = top_indices(pairs, scores, WIDTH)
    neural_eligible = np.isin(selected, neural_shortlist)
    gte = align(rows, EXPERIMENT / f'{part}_wide_scores.csv', keys, allow_missing=width > WIDTH).copy()
    if not np.isfinite(gte[neural_eligible]).all():
        raise ValueError(f'The GTE scores are missing for {part}')
    gte[~neural_eligible] = np.nan
    signals = pd.DataFrame(dict(anchor=scores[selected], lexical=rows.Score.to_numpy(),
                                bge=bge, adapted=local, jina1=jina.forward, jina2=jina.reverse, gte=gte))
    if use_wide_jina:
        expanded = align(rows, EXPERIMENT / f'{part}_jina20.csv', keys, allow_missing=width > WIDTH)
        if not np.isfinite(expanded[neural_eligible]).all():
            raise ValueError(f'The wide Jina scores are missing for {part}')
        signals['jina20'] = expanded
    if use_nemotron:
        signals['nemotron'] = align(rows, EXPERIMENT / f'{part}_nemotron.csv', keys, allow_missing=True)
    lexical_matches = rows[keys].merge(lexical[keys + list(TEXT_COLUMNS)], on=keys, sort=False, validate='one_to_one')
    raw = pd.concat([signals, lexical_matches[list(TEXT_COLUMNS)]], axis=1)
    groups = raw.groupby(rows.QueryId.to_numpy(), sort=False)
    ranks = groups.rank(pct=True).add_suffix('_rank')
    difference = (groups.transform('max') - raw).add_suffix('_from_best')
    return rows, pd.concat([raw, ranks, difference], axis=1)


def reorder(block, base, signal, weight):
    pairs, scores, *_ = block
    continuous = continuous_anchor(block, base)
    original = top_indices(pairs, scores, WIDTH)
    chosen = top_indices(pairs, continuous, WIDTH)
    values = np.full(len(pairs), np.nan)
    values[original] = signal
    return fuse_scores(pairs, continuous, chosen, values[chosen], weight)
