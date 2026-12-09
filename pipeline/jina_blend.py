import gc
import numpy as np
import pandas as pd
from query_data import HERE, KEYS, WORK, _texts, fuse_scores, top_indices, within_query_standardize
from domains import match_domains
from first_stages import DATA, FIRST, RUN, TEST_KEYS, WIDTH, anchor, read_features, rerank_bge
from solution import save_csv


CACHE = HERE / 'jina_blend'


def select_texts(pairs, scores, width, passages, keys):
    selected = top_indices(pairs, scores, width)
    rows = pairs.iloc[selected][keys].reset_index(drop=True)
    texts = rows.merge(passages[keys + ['Query', 'Passage']], on=keys, how='left', validate='one_to_one', sort=False)
    if texts[['Query', 'Passage']].isna().any().any():
        raise ValueError('Missing text for Jina candidates')
    return texts


def cached_jina(texts, name, keys, reverse=False):
    file = CACHE / f'{name}.csv'
    if not file.exists():
        from jina_model import get_listwise_model
        from neural_inference import score_lists

        ordered = pd.concat([group.iloc[::-1] for _, group in texts.groupby('QueryId', sort=False)]) if reverse else texts
        ordered = ordered.reset_index(drop=True)
        label = 'reverse' if reverse else 'forward'
        print(f'{name}: Jina {label}, {ordered.QueryId.nunique():,} queries', flush=True)
        result = ordered[keys].assign(Prediction=score_lists(ordered, get_listwise_model(), batch_size=12))
        save_csv(result, file)
    result = texts[keys].merge(pd.read_csv(file), on=keys, how='left', validate='one_to_one', sort=False)
    if not np.isfinite(result.Prediction).all():
        raise ValueError(f'Incomplete Jina predictions for {name}')
    return result.Prediction.to_numpy()


def blend(pairs, scores, forward, reverse, setting):
    mode, top, weight = setting
    all12 = top_indices(pairs, scores, 12)
    all_logits = np.full(len(pairs), np.nan)
    if mode == 'ensemble':
        qids = pairs.QueryId.to_numpy()[all12]
        forward = .5 * (within_query_standardize(forward, qids) + within_query_standardize(reverse, qids))
    all_logits[all12] = forward
    shortlist = top_indices(pairs, scores, top)
    return fuse_scores(pairs, scores, shortlist, all_logits[shortlist], weight)


def name(setting):
    mode, top, weight = setting
    return f'{mode}_{top}_{weight:.2f}'


def reserve_pairs():
    from query_data import SAMPLE

    available = pd.read_csv(WORK / 'validation-42/query-scores.csv', usecols=KEYS + ['Label', 'Score'])
    qrels = pd.read_csv(DATA / 'vkmarco-doctrain-qrels.tsv', sep=r'\s+', header=None, usecols=[0])
    qids = np.sort(qrels[0].unique())
    np.random.default_rng(42).shuffle(qids)
    start = max(start + count for start, count in SAMPLE.values())
    reserve = qids[start:int(len(qids) * .2)]
    pairs = available.loc[available.QueryId.isin(reserve)].reset_index(drop=True)
    if set(pairs.QueryId) != set(reserve):
        raise ValueError('Missing original first-stage predictions for the validation reserve')
    return pairs


def reserve_stage(pairs):
    output = CACHE / 'reserve_stage.csv'
    passages_file = CACHE / 'reserve_passages.csv'
    if output.exists():
        return pd.read_csv(output, float_precision='round_trip')
    first = top_indices(pairs, pairs.Score.to_numpy(), FIRST)
    shortlist = top_indices(pairs, pairs.Score.to_numpy(), WIDTH)
    rows = pairs.iloc[shortlist][KEYS + ['Score']].reset_index(drop=True)
    if passages_file.exists():
        texts = pd.read_csv(passages_file, keep_default_na=False, float_precision='round_trip')
        if not rows[KEYS].equals(texts[KEYS]):
            raise ValueError('Cached passages do not match validation shortlist')
    else:
        queries, passages = _texts(DATA, rows.QueryId.tolist(), rows.DocumentId.tolist(), 'query')
        texts = rows.assign(Query=queries, Passage=passages, IsFirst=np.isin(shortlist, first))
        save_csv(texts, passages_file)
    raw_file = CACHE / 'reserve_bge.csv'
    if not raw_file.exists():
        from neural_inference import load_cross, shared_layer_check, shared_pair_scores
        import torch

        base = HERE / 'bge'
        adapted = HERE / 'adapted_bge/bge'
        shared_layer_check(base, adapted, 20)
        tokenizer, original_model = load_cross(base)
        _, adapted_model = load_cross(adapted)
        original, alternative = shared_pair_scores(texts, original_model, adapted_model, tokenizer, 64)
        save_csv(texts[KEYS].assign(original=original, adapted=alternative), raw_file)
        del original_model, adapted_model
        gc.collect()
        torch.mps.empty_cache()
    raw = pd.read_csv(raw_file)
    if not raw[KEYS].equals(rows[KEYS]):
        raise ValueError('BGE validation predictions and candidate rows are out of order')
    lexical, _ = read_features()
    hosts = match_domains(DATA, lexical.DocumentId.unique())
    allowed = lexical.loc[lexical.QueryId.isin(pairs.QueryId.unique())].drop(columns='Label')
    stage = rerank_bge(texts, allowed, hosts, raw.original.to_numpy(), raw.loc[texts.IsFirst, 'adapted'].to_numpy(), KEYS)
    save_csv(stage, output)
    return stage
