import importlib.util
import json
import sys
from time import perf_counter
import numpy as np
import pandas as pd
from jina_wide import EXPERIMENT
from ranking_features import HERE, align, read_blocks, within_query_standardize
from solution import save_csv


MODEL = HERE / 'nemotron'


MAX_LENGTH = 192


def load_model(device):
    import torch
    from transformers import AutoTokenizer

    spec = importlib.util.spec_from_file_location('nemotron_bidirectional', MODEL / 'llama_bidirectional_model.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False, padding_side='left')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if device == 'mps' else torch.float32
    model = module.LlamaBidirectionalForSequenceClassification.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True, dtype=dtype, attn_implementation='sdpa',
    ).to(device).eval()
    return tokenizer, model


def score_texts(texts, tokenizer, model, batch_size, device):
    import torch

    prompts = [f'question:{query} \n \n passage:{passage}' for query, passage in zip(texts.Query, texts.Passage)]
    encoded = tokenizer(prompts, max_length=MAX_LENGTH, truncation=True, return_attention_mask=False)['input_ids']
    sizes = np.array([len(row) for row in encoded])
    order = np.argsort(sizes, kind='stable')
    values = np.empty(len(texts), dtype=np.float32)
    next_report = 2000
    started = perf_counter()
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            indexes = order[start:start + batch_size]
            packed = tokenizer.pad({'input_ids': [encoded[row] for row in indexes]}, return_tensors='pt').to(device)
            logits = model(**packed, use_cache=False).logits.flatten().float().cpu().numpy()
            values[indexes] = logits
            finished = start + len(indexes)
            if finished >= next_report:
                seconds = perf_counter() - started
                print(f'{finished:,}/{len(texts):,} Nemotron pairs, {seconds:.1f} s ({finished / seconds:.1f} pairs/s)', flush=True)
                next_report += 2000
    if not np.isfinite(values).all():
        raise ValueError('Non-finite Nemotron scores')
    return values


def load_mlx():
    sys.path.insert(0, str(HERE / 'mlx_packages'))
    import mlx.core as mx
    from mlx_lm.models.llama import LlamaModel, ModelArgs
    from transformers import AutoTokenizer

    configuration = json.loads((MODEL / 'config.json').read_text())
    body = LlamaModel(ModelArgs.from_dict(configuration))
    weights = mx.load(str(MODEL / 'model.safetensors'))
    body.load_weights([(key.removeprefix('model.'), value.astype(mx.float16))
                       for key, value in weights.items() if key.startswith('model.')], strict=True)
    classifier = weights['score.weight'].astype(mx.float16)
    mx.eval(body.parameters(), classifier)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False, padding_side='left')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, body, classifier


def score_mlx(texts, tokenizer, model, batch_size, checkpoint=None, skip_full_mask=False):
    import mlx.core as mx

    body, classifier = model
    prompts = [f'question:{query} \n \n passage:{passage}' for query, passage in zip(texts.Query, texts.Passage)]
    ids = tokenizer(prompts, max_length=MAX_LENGTH, truncation=True, return_attention_mask=False)['input_ids']
    lengths = np.array([len(row) for row in ids])
    order = np.argsort(lengths, kind='stable')
    keys = [name for name in ('ObjectId', 'QueryId', 'DocumentId') if name in texts]
    row_hashes = pd.util.hash_pandas_object(texts[keys], index=False).to_numpy()
    scores = np.full(len(texts), np.nan, dtype=np.float32)
    if checkpoint is not None and checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as saved:
            if not np.array_equal(saved['ids'], row_hashes):
                raise ValueError('Nemotron checkpoint has different candidate IDs')
            scores = saved['scores'].copy()
    started = perf_counter()
    mark = 2000
    for offset in range(0, len(order), batch_size):
        indexes = order[offset:offset + batch_size]
        if np.isfinite(scores[indexes]).all():
            continue
        packed = tokenizer.pad({'input_ids': [ids[row] for row in indexes]}, return_tensors='np')
        valid = mx.array(packed['attention_mask']).astype(mx.bool_)
        no_padding = lengths[indexes[0]] == lengths[indexes[-1]]
        mask = None if skip_full_mask and no_padding else valid[:, None, None, :]
        hidden = body.embed_tokens(mx.array(packed['input_ids']))
        for layer in body.layers:
            hidden = layer(hidden, mask)
        hidden = body.norm(hidden)
        pooled = mx.sum(mx.where(valid[:, :, None], hidden, 0).astype(mx.float32), axis=1) / valid.sum(axis=1)[:, None]
        logits = pooled.astype(mx.float16) @ classifier.T
        scores[indexes] = np.asarray(logits.flatten().astype(mx.float32))
        finished = offset + len(indexes)
        if checkpoint is not None and (offset // batch_size + 1) % 8 == 0:
            temporary = checkpoint.with_suffix('.tmp')
            with temporary.open('wb') as stream:
                np.savez(stream, ids=row_hashes, scores=scores)
            temporary.replace(checkpoint)
        if finished >= mark:
            seconds = perf_counter() - started
            print(f'{finished:,}/{len(texts):,} Nemotron pairs with MLX, {seconds:.1f} s ({finished / seconds:.1f} pairs/s)', flush=True)
            mark += 2000
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite MLX Nemotron scores')
    return scores


def score(parts, use_mlx=False, mlx_batch=48, skip_full_mask=False):
    if all((EXPERIMENT / f'{part}_nemotron.csv').exists() for part in parts):
        return
    device = 'mps'
    _, _, _, _, example, *_ = read_blocks('fresh')
    sample = example.iloc[::20].iloc[:96].reset_index(drop=True)
    started = perf_counter()
    if use_mlx:
        import gc
        import torch

        tokenizer, reference = load_model(device)
        before = score_texts(sample, tokenizer, reference, 32, device)
        del reference
        gc.collect()
        torch.mps.empty_cache()
        tokenizer, body, classifier = load_mlx()
        model = (body, classifier)
        after = score_mlx(sample, tokenizer, model, 48)
    else:
        tokenizer, model = load_model(device)
        before = score_texts(sample, tokenizer, model, 1, device)
        after = score_texts(sample, tokenizer, model, 32, device)
    error = float(np.max(np.abs(before - after)))
    relative_error = error / max(np.ptp(before), 1.)
    tolerance = .10 if use_mlx else .06
    if error > tolerance or relative_error > .005:
        raise ValueError(f'Nemotron padding changes logits by {error:.4f}')
    print(f'Nemotron check: maximum difference {error:.6f}, {relative_error:.2%} of the logit range ({perf_counter() - started:.1f} s)', flush=True)
    for part in parts:
        output = EXPERIMENT / f'{part}_nemotron.csv'
        if output.exists():
            continue
        _, _, _, _, texts, *_, keys = read_blocks(part)
        print(f'{part}: {texts.QueryId.nunique():,} queries with {len(texts):,} candidates', flush=True)
        if use_mlx:
            values = score_mlx(texts, tokenizer, model, mlx_batch, checkpoint=output.with_suffix('.npz'),
                               skip_full_mask=skip_full_mask)
        else:
            values = score_texts(texts, tokenizer, model, 32, device)
        save_csv(texts[keys].assign(Prediction=values), output)


def mix_top(block, baseline, neural, weight):
    groups = block[3].QueryId.to_numpy()
    first = within_query_standardize(baseline, groups)
    second = within_query_standardize(neural, groups)
    return (1 - weight) * first + weight * second
