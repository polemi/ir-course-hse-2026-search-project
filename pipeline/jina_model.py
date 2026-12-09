import sys
from time import perf_counter
import numpy as np
from query_data import HERE


CAP = 12


def get_listwise_model():
    sys.path.insert(0, str(HERE / 'mlx_packages'))
    sys.path.insert(0, str(HERE / 'jina'))
    import inspect
    import modeling
    from mlx_lm.models.base import create_attention_mask, create_causal_mask
    from rerank import MLXReranker

    if 'window_size' not in inspect.signature(create_attention_mask).parameters:
        def attention_mask(hidden, cache=None, window_size=None):
            length = hidden.shape[1]
            if window_size is None or length <= window_size:
                return create_attention_mask(hidden, [cache] if cache is not None else None)
            return create_causal_mask(length, 0, window_size=window_size)

        modeling.create_attention_mask = attention_mask
    return MLXReranker(model_path=str(HERE / 'jina'), block_size=CAP, max_length=2600,
                       max_query_length=144, max_doc_length=129)


def score_listwise(texts, reranker):
    prediction = np.empty(len(texts), dtype=np.float32)
    start = perf_counter()
    for progress, (_, group) in enumerate(texts.groupby('QueryId', sort=False), 1):
        order = group.index.to_numpy()
        results = reranker.rerank(group.Query.iloc[0], group.Passage.tolist())
        if sorted(row['index'] for row in results) != list(range(len(group))):
            raise ValueError('Listwise scorer omitted a document')
        for row in results:
            prediction[order[row['index']]] = row['relevance_score']
        if progress % 25 == 0:
            print(f'Jina listwise: {progress} queries in {perf_counter() - start:.1f} s', flush=True)
    if not np.isfinite(prediction).all():
        raise ValueError('Non-finite listwise scores')
    return prediction
