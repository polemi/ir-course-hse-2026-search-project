import sys
import numpy as np
import pandas as pd
from query_data import _texts
from ranking_features import DATA, EXPERIMENT, read_blocks, save_csv, select_texts, top_indices


WIDTH = 24


def gte_texts(parts, width):
    from jina_blend import CACHE, HERE, RUN

    text_paths = {'fresh': HERE / 'fresh38_passages.csv.gz', 'reserve': CACHE / 'reserve_passages.csv',
                  'test': RUN / 'test_passages.csv'}
    frames = {}
    for part in parts:
        pairs, scores, _, _, _, _, _, _, keys = read_blocks(part)
        passages = pd.read_csv(text_paths[part], keep_default_na=False, usecols=keys + ['Query', 'Passage'])
        frames[part] = select_texts(pairs, scores, width, passages, keys)
    all_rows = pd.concat(frames.values(), ignore_index=True)
    _, head = _texts(DATA, all_rows.QueryId.tolist(), all_rows.DocumentId.tolist(), 'head')
    start = 0
    for part, frame in frames.items():
        beginnings = head[start:start + len(frame)]
        merged = [passage if passage == beginning else passage + '\n' + beginning.partition('\n')[2]
                  for passage, beginning in zip(frame.Passage, beginnings)]
        frames[part] = frame.assign(Passage=merged)
        start += len(frame)
    return frames


def score(parts, width=WIDTH):
    pending = [part for part in parts if not (EXPERIMENT / f'{part}_wide_scores.csv').exists()]
    if not pending:
        return
    frames = gte_texts(pending, width)
    sys.path.insert(0, str(EXPERIMENT / 'packages'))
    from neural_inference import load_cross, pair_scores

    tokenizer, model = load_cross(EXPERIMENT / 'model')
    for part, frame in frames.items():
        keys = [name for name in frame if name not in ('Query', 'Passage')]
        print(f'{part}: GTE over two passages for {len(frame):,} candidates', flush=True)
        logits = pair_scores(frame, model, tokenizer, 64, max_length=256)
        save_csv(frame[keys].assign(Prediction=logits), EXPERIMENT / f'{part}_wide_scores.csv')


def continuous_anchor(block, recovered):
    pairs, scores, shortlist, *_ = block
    continuous = scores.copy()
    group = pairs.QueryId.to_numpy()
    for positions in pd.Series(shortlist).groupby(group[shortlist], sort=False).indices.values():
        indices = shortlist[positions]
        order = indices[np.argsort(-recovered[positions], kind='stable')]
        continuous[order] = np.sort(scores[indices])[::-1]
    return continuous
