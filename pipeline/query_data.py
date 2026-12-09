from time import perf_counter
import numpy as np
import pandas as pd
from neural import _texts, fuse_scores, top_indices
from paths import DATA, HERE, ROOT, WORK


KEYS = ['QueryId', 'DocumentId']


TOP = 20


SAMPLE = {'fit': (1024, 800), 'fresh': (1824, 480)}


def load_split(name):
    start, count = SAMPLE[name]
    data = DATA
    qrels = pd.read_csv(data / 'vkmarco-doctrain-qrels.tsv', sep=r'\s+', header=None, usecols=[0])
    qids = np.sort(qrels[0].unique())
    np.random.default_rng(42).shuffle(qids)
    selected = qids[start:start + count]
    ltr = pd.read_csv(WORK / 'validation-42/query-scores.csv', usecols=KEYS + ['Label', 'Score', 'bm25f'])
    ltr = ltr[ltr.QueryId.isin(selected)].reset_index(drop=True)
    return data, ltr


def get_passages(data, frame, name):
    short = top_indices(frame, frame.Score.to_numpy(), TOP)
    pairs = frame.iloc[short]
    path = HERE / f'{name}_passages.csv.gz'
    if not path.exists():
        query, passage = _texts(data, pairs.QueryId.tolist(), pairs.DocumentId.tolist(), 'query')
        pairs[KEYS].assign(Query=query, Passage=passage).to_csv(path, index=False)
    texts = pd.read_csv(path, keep_default_na=False)
    if not texts[KEYS].equals(pairs[KEYS].reset_index(drop=True)):
        raise ValueError('Cached passages do not match validation shortlist')
    return texts


def score(texts, directory, threads, device, max_length=128):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    dtype = torch.float16 if device == 'mps' else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False,
        use_safetensors=True, attn_implementation='sdpa', dtype=dtype,
    ).to(device).eval()
    queries = texts.Query.tolist()
    passages = texts.Passage.tolist()
    order = sorted(range(len(texts)), key=lambda index: len(queries[index]) + len(passages[index]))
    prediction = np.empty(len(order), dtype=np.float32)
    started = perf_counter()
    with torch.inference_mode():
        for start in range(0, len(order), 16):
            indexes = order[start:start + 16]
            batch = tokenizer([queries[i] for i in indexes], [passages[i] for i in indexes],
                              padding=True, truncation=True, max_length=max_length, pad_to_multiple_of=16,
                              return_tensors='pt').to(device)
            logits = model(**batch).logits.float().cpu().numpy()
            if logits.shape == (len(indexes), 1):
                prediction[indexes] = logits[:, 0]
            elif logits.shape == (len(indexes), 2):
                labels = {str(label).lower(): i for i, label in model.config.id2label.items()}
                positive = labels.get('relevant', labels.get('label_1', 1))
                prediction[indexes] = logits[:, positive] - logits[:, 1 - positive]
            else:
                raise ValueError(f'Unexpected model output {logits.shape}')
            if (start // 16 + 1) % 40 == 0:
                print(f'{directory.name}: {start + len(indexes)}/{len(order)} in {perf_counter() - started:.1f} s', flush=True)
    if not np.isfinite(prediction).all():
        raise ValueError('Non-finite reranker scores')
    return prediction


def within_query_standardize(values, qids):
    series = pd.Series(values, dtype=float)
    by_query = series.groupby(qids, sort=False)
    spread = by_query.transform('std').fillna(0).to_numpy()
    centered = (series - by_query.transform('mean')).to_numpy()
    return np.divide(centered, spread, out=np.zeros_like(centered), where=spread > 1e-10)
