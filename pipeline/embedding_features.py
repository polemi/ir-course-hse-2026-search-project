from time import perf_counter
import numpy as np
import pandas as pd
from jina_wide import EXPERIMENT, FILES
from candidate_lists import data as anchor_data, ranking_pairs, select_texts
from ranking_features import HERE, align, top_indices
from solution import save_csv


WIDTH = 16


SIGNALS = ('passage', 'title', 'neighbors', 'top_neighbors')


def load_encoder(device, name='user2'):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(3)
    if device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS is unavailable')
    directory = HERE / name
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    options = {'dtype': torch.float16} if name == 'user2-base' and device == 'mps' else {}
    model = AutoModel.from_pretrained(directory, local_files_only=True, trust_remote_code=False,
                                     use_safetensors=True, reference_compile=False, attn_implementation='sdpa', **options)
    return model.eval().to(device), tokenizer, torch.device(device)


def embeddings(runtime, texts, length, batch_size):
    import torch
    from torch.nn import functional as F

    model, tokenizer, device = runtime
    unique = pd.Index(texts).unique()
    indices = unique.get_indexer(texts)
    tokens = tokenizer(unique.tolist(), truncation=True, max_length=length)['input_ids']
    ordered = np.argsort([len(row) for row in tokens], kind='stable')
    matrix = np.empty((len(unique), model.config.hidden_size), dtype=np.float32)
    started = perf_counter()
    with torch.inference_mode():
        for start in range(0, len(ordered), batch_size):
            batch = ordered[start:start + batch_size]
            packed = tokenizer.pad({'input_ids': [tokens[i] for i in batch]}, padding=True,
                                   pad_to_multiple_of=8, return_tensors='pt').to(device)
            representations = model(**packed).last_hidden_state.float()
            mask = packed.attention_mask.unsqueeze(-1)
            pooled = (representations * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            matrix[batch] = F.normalize(pooled, dim=1).cpu().numpy()
            if start == 0 or start // batch_size % 40 == 39:
                print(f'USER2: {start + len(batch):,}/{len(ordered):,} texts in {perf_counter() - started:.1f} s', flush=True)
    if not np.isfinite(matrix).all():
        raise ValueError('Non-finite USER2 embeddings')
    return matrix[indices]


def candidates(part):
    pairs, keys, scores = anchor_data(part)
    positions = top_indices(ranking_pairs(pairs), scores, WIDTH)
    return pairs, keys, scores, positions


def score(part, runtime):
    output = EXPERIMENT / f'{part}_dense_margin.csv'
    if output.exists():
        return
    pairs, keys, anchor, positions = candidates(part)
    passages = pd.read_csv(FILES[part], usecols=[*keys, 'Query', 'Passage'], keep_default_na=False)
    texts = select_texts(pairs, anchor, WIDTH, passages, keys)
    print(f'{part}: USER2 for {len(texts):,} candidates', flush=True)
    query = embeddings(runtime, 'search_query: ' + texts.Query, 48, 96)
    title = embeddings(runtime, 'search_document: ' + texts.Passage.str.partition('\n')[0], 64, 96)
    passage = embeddings(runtime, 'search_document: ' + texts.Passage, 152, 64)
    similarity = (query * passage).sum(axis=1)
    title_similarity = (query * title).sum(axis=1)
    center = np.zeros(len(texts))
    top_center = np.zeros(len(texts))
    for group in texts.groupby('QueryId', sort=False).indices.values():
        size = len(group)
        if size < 2:
            continue
        vector = passage[group]
        agreement = vector @ vector.T
        np.fill_diagonal(agreement, 0)
        center[group] = agreement.sum(axis=1) / (size - 1)
        weight = 1 / (np.arange(size) + 2.0) ** 2
        top_center[group] = (agreement @ weight) / (weight.sum() - weight)
    result = texts[keys].assign(passage=similarity, title=title_similarity,
                                neighbors=center, top_neighbors=top_center)
    save_csv(result, output)


def features(part):
    pairs, keys, anchor, positions = candidates(part)
    rows = pairs.iloc[positions].reset_index(drop=True)
    cached = EXPERIMENT / f'{part}_dense_margin.csv'
    base = pd.DataFrame({name: align(rows, cached, keys, name) for name in SIGNALS})
    base['anchor'] = anchor[positions]
    comparison = base.groupby(rows.QueryId, sort=False)
    spread = comparison.transform('std').replace(0, 1)
    centered = ((base - comparison.transform('mean')) / spread).fillna(0)
    ranks = comparison.rank(pct=True)
    wide = pd.concat([base, centered.add_suffix('_z'), ranks.add_suffix('_rank'),
                      spread.add_suffix('_spread')], axis=1)
    return rows, wide, centered
