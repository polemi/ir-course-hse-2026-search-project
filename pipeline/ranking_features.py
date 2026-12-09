import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from jina_blend import CACHE, DATA, HERE, KEYS, RUN, TEST_KEYS, anchor, blend, read_features, reserve_pairs, select_texts, top_indices, within_query_standardize
from query_data import fuse_scores, load_split
from solution import save_csv


EXPERIMENT = HERE / 'gte_exp'


REFERENCE = ('ensemble', 12, .55)


TEXT_COLUMNS = ('bm25f', 'stem_bm25f', 'bm25_title', 'bm25_body', 'idf_coverage_all', 'lm_body',
                'exact_coverage_title', 'exact_coverage_body', 'minspan_body', 'tf_cos_title', 'tf_cos_body')


def read_blocks(part):
    if part == 'fresh':
        _, pairs = load_split('fresh')
        stage_file, text_file = HERE / 'more_stage_fresh_scores.csv', HERE / 'fresh38_passages.csv.gz'
        forward_file, reverse_file = HERE / 'fresh_jina_scores.csv', CACHE / 'development_reverse.csv'
    elif part == 'reserve':
        pairs = reserve_pairs()
        stage_file, text_file = CACHE / 'reserve_stage.csv', CACHE / 'reserve_passages.csv'
        forward_file, reverse_file = CACHE / 'reserve_forward.csv', CACHE / 'reserve_reverse.csv'
    else:
        pairs = pd.read_csv(RUN / 'initial_test.csv')
        stage_file, text_file = RUN / 'stage_test.csv', RUN / 'test_passages.csv'
        forward_file, reverse_file = RUN / 'jina_test.csv', CACHE / 'test_reverse.csv'
    keys = TEST_KEYS if part == 'test' else KEYS
    stage = pd.read_csv(stage_file)
    scores = anchor(pairs, stage)
    shortlist = top_indices(pairs, scores, 12)
    rows = pairs.iloc[shortlist].reset_index(drop=True)
    passages = pd.read_csv(text_file, keep_default_na=False, usecols=keys + ['Query', 'Passage'])
    texts = select_texts(pairs, scores, 12, passages, keys)
    forward = align(texts, forward_file, keys)
    reverse = align(texts, reverse_file, keys)
    reference = blend(pairs, scores, forward, reverse, REFERENCE)
    return pairs, scores, shortlist, rows, texts, forward, reverse, reference, keys


def align(rows, source, keys, column='Prediction', allow_missing=False):
    saved = pd.read_csv(source, usecols=keys + [column], float_precision='round_trip')
    result = rows[keys].merge(saved, on=keys, how='left', validate='one_to_one', sort=False)[column].to_numpy()
    if not allow_missing and not np.isfinite(result).all():
        raise ValueError(f'Score coverage mismatch for {source}')
    return result


def design(block, part, lexical, use_gte=False):
    _, scores, shortlist, rows, texts, forward, reverse, _, keys = block
    group = rows.QueryId.to_numpy()
    if part == 'fresh':
        bge = align(rows, HERE / 'fresh38_bge.csv', keys)
        adapted = align(rows, HERE / 'fresh20_adapted_bge.csv', keys, allow_missing=True)
    elif part == 'reserve':
        bge = align(rows, CACHE / 'reserve_bge.csv', keys, 'original')
        adapted = align(rows, CACHE / 'reserve_bge.csv', keys, 'adapted', allow_missing=True)
    else:
        bge = align(rows, RUN / 'bge_test.csv', ['ObjectId'])
        adapted = align(rows, RUN / 'adapted_test.csv', ['ObjectId'], allow_missing=True)
    z_anchor = within_query_standardize(scores[shortlist], group)
    forward_z = within_query_standardize(forward, group)
    reverse_z = within_query_standardize(reverse, group)
    z_jina = within_query_standardize(.5 * (forward_z + reverse_z), group)
    base = .45 * z_anchor + .55 * z_jina
    matched = rows[keys].merge(lexical[keys + list(TEXT_COLUMNS)], on=keys, validate='one_to_one', sort=False)
    view = pd.DataFrame(dict(anchor=scores[shortlist], jina_forward=forward, jina_reverse=reverse,
                             ltr=rows.Score.to_numpy(), bge=bge, adapted=adapted))
    if use_gte:
        suffix = '_adapted' if use_gte == 'adapted' else ''
        view['gte'] = align(rows, EXPERIMENT / f'{part}_scores{suffix}.csv', keys)
    if use_gte == 'adapted':
        view['gte_base'] = align(rows, EXPERIMENT / f'{part}_scores.csv', keys)
    normalized = view.apply(lambda col: within_query_standardize(col.to_numpy(), group)).fillna(0)
    normalized['jina'] = z_jina
    normalized['jina_disagreement'] = np.abs(forward_z - reverse_z)
    normalized['reference'] = base
    lexical_z = matched[list(TEXT_COLUMNS)].apply(lambda col: within_query_standardize(col.to_numpy(), group)).fillna(0)
    compact = pd.concat([normalized, lexical_z], axis=1)
    groups = view.groupby(group, sort=False)
    query = pd.DataFrame(dict(query_words=texts.Query.str.split().str.len(), agreement=forward_z * reverse_z))
    query['agreement'] = query.groupby(group, sort=False).agreement.transform('mean')
    wide = pd.concat([compact, view.add_suffix('_raw'), groups.transform('std').add_suffix('_std'),
                      groups.rank(pct=True).add_suffix('_rank'), matched[list(TEXT_COLUMNS)].add_suffix('_raw'), query], axis=1)
    return compact, wide, base


def fit_linear(design, rows, reference):
    x = design.to_numpy()
    labels = rows.Label.to_numpy()
    differences = []
    weights = []
    for positions in rows.groupby('QueryId', sort=False).indices.values():
        gain = np.exp2(labels[positions]) - 1
        top = np.argsort(-reference[positions], kind='stable')
        position = np.empty_like(top)
        position[top] = np.arange(len(top))
        discount = np.where(position < 10, 1 / np.log2(position + 2), 0)
        high, low = np.where(gain[:, None] > gain[None, :])
        importance = (gain[high] - gain[low]) * np.abs(discount[high] - discount[low])
        if importance.sum() > 0:
            differences.append(x[positions[high]] - x[positions[low]])
            weights.append(importance / importance.sum())
    matrix = np.concatenate(differences)
    weight = np.concatenate(weights) / len(weights)

    def objective(coefficients):
        margin = matrix @ coefficients
        loss = np.dot(weight, np.logaddexp(0., -margin)) + .05 * np.dot(coefficients, coefficients)
        gradient = matrix.T @ (-weight * expit(-margin)) + .10 * coefficients
        return loss, gradient

    result = minimize(objective, np.zeros(matrix.shape[1]), method='L-BFGS-B', jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def linear_score(training, fit_rows, features, candidate_rows, weight):
    inputs, _, reference = training
    coefficients = fit_linear(inputs, fit_rows, reference)
    compact, _, base = features
    raw = compact.to_numpy() @ coefficients
    linear = within_query_standardize(raw, candidate_rows.QueryId.to_numpy())
    return (1 - weight) * base + weight * linear
