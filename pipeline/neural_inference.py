from time import perf_counter
import numpy as np
import pandas as pd
from query_data import HERE
from solution import save_csv


def load_cross(path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.float16, attn_implementation='sdpa',
    ).to('mps').eval()
    return tokenizer, model


def pair_scores(rows, model, tokenizer, batch_size, max_length=128):
    import torch

    tokens = tokenizer(rows.Query.tolist(), rows.Passage.tolist(), truncation=True, max_length=max_length,
                       padding=False, return_attention_mask=False, return_token_type_ids=False)['input_ids']
    sizes = np.array([len(row) for row in tokens], dtype=np.int16)
    order = np.argsort(sizes, kind='stable')
    result = np.empty(len(rows), dtype=np.float32)
    started = perf_counter()
    next_report = 2000
    with torch.inference_mode():
        for offset in range(0, len(order), batch_size):
            indexes = order[offset:offset + batch_size]
            width = int(sizes[indexes[-1]])
            packed = np.full((len(indexes), width), tokenizer.pad_token_id, dtype=np.int64)
            for row, index in enumerate(indexes):
                packed[row, :sizes[index]] = tokens[index]
            input_ids = torch.from_numpy(packed).to('mps')
            kwargs = {}
            if sizes[indexes[0]] != width:
                mask = np.arange(width)[None, :] < sizes[indexes, None]
                kwargs['attention_mask'] = torch.from_numpy(mask).to('mps')
            logits = model(input_ids=input_ids, **kwargs).logits.reshape(-1).float().cpu().numpy()
            result[indexes] = logits
            finished = offset + len(indexes)
            if finished >= next_report:
                seconds = perf_counter() - started
                print(f'{finished:,}/{len(rows):,} pairs, {seconds:.1f} s, {finished / seconds:.1f} pairs/s', flush=True)
                next_report += 2000
    if not np.isfinite(result).all():
        raise ValueError('Non-finite test reranker predictions')
    return result


def shared_layer_check(base, adapted, shared):
    import torch
    from safetensors import safe_open

    prefixes = ('roberta.embeddings.', *(f'roberta.encoder.layer.{i}.' for i in range(shared)))
    with safe_open(base / 'model.safetensors', framework='pt', device='cpu') as first:
        with safe_open(adapted / 'model.safetensors', framework='pt', device='cpu') as second:
            checked = [key for key in first.keys() if key.startswith(prefixes)]
            target_keys = set(second.keys())
            suffixes = {'LayerNorm.weight': 'LayerNorm.gamma', 'LayerNorm.bias': 'LayerNorm.beta'}
            mapped = {key: key for key in checked}
            for key in checked:
                for source_suffix, target_suffix in suffixes.items():
                    if key not in target_keys and key.endswith(source_suffix):
                        mapped[key] = key[:-len(source_suffix)] + target_suffix
            if not checked or not set(mapped.values()) <= target_keys:
                raise ValueError('The shared BGE layer names do not match')
            for key, target_key in mapped.items():
                original = first.get_tensor(key).to(torch.float16)
                tuned = second.get_tensor(target_key)
                if not torch.equal(original, tuned):
                    raise ValueError(f'The frozen BGE parameter changed: {key}')
    print(f'Checked {len(checked)} unchanged tensors across {shared} frozen layers', flush=True)


def shared_pair_scores(rows, original, adapted, tokenizer, batch_size, shared=20):
    import torch

    tokens = tokenizer(rows.Query.tolist(), rows.Passage.tolist(), truncation=True, max_length=128,
                       padding=False, return_attention_mask=False, return_token_type_ids=False)['input_ids']
    sizes = np.array([len(row) for row in tokens], dtype=np.int16)
    order = np.argsort(sizes, kind='stable')
    rerank = rows.IsFirst.to_numpy(dtype=bool)
    primary = np.empty(len(rows), dtype=np.float32)
    alternative = np.full(len(rows), np.nan, dtype=np.float32)
    layers = original.roberta.encoder.layer
    tuned_layers = adapted.roberta.encoder.layer
    started = perf_counter()
    next_report = 2000

    def padding_mask(embeddings, mask, position):
        effective, _ = original.roberta._create_attention_masks(
            attention_mask=mask, encoder_attention_mask=None, embedding_output=embeddings,
            encoder_hidden_states=None, cache_position=position, past_key_values=None,
        )
        return effective

    with torch.inference_mode():
        for offset in range(0, len(order), batch_size):
            indexes = order[offset:offset + batch_size]
            width = int(sizes[indexes[-1]])
            packed = np.full((len(indexes), width), tokenizer.pad_token_id, dtype=np.int64)
            for row, index in enumerate(indexes):
                packed[row, :sizes[index]] = tokens[index]
            ids = torch.from_numpy(packed).to('mps')
            mask = None
            if sizes[indexes[0]] != width:
                mask = torch.from_numpy(np.arange(width)[None, :] < sizes[indexes, None]).to('mps')
            position = torch.arange(width, device='mps')
            hidden = original.roberta.embeddings(input_ids=ids)
            effective = padding_mask(hidden, mask, position)
            for layer in layers[:shared]:
                hidden = layer(hidden, attention_mask=effective, cache_position=position)
            base_logits = hidden
            for layer in layers[shared:]:
                base_logits = layer(base_logits, attention_mask=effective, cache_position=position)
            primary[indexes] = original.classifier(base_logits).reshape(-1).float().cpu().numpy()

            later = np.flatnonzero(rerank[indexes])
            if later.size:
                selection = torch.as_tensor(later, device='mps')
                alternate_logits = hidden.index_select(0, selection)
                changed = mask.index_select(0, selection) if mask is not None else None
                alternate_mask = padding_mask(alternate_logits, changed, position)
                for layer in tuned_layers[shared:]:
                    alternate_logits = layer(alternate_logits, attention_mask=alternate_mask, cache_position=position)
                alternative[indexes[later]] = adapted.classifier(alternate_logits).reshape(-1).float().cpu().numpy()
            done = offset + len(indexes)
            if done >= next_report:
                duration = perf_counter() - started
                print(f'{done:,}/{len(rows):,} pairs, {duration:.1f} s, {done / duration:.1f} pairs/s, both models', flush=True)
                next_report += 2000
    if not np.isfinite(primary).all() or not np.isfinite(alternative[rerank]).all():
        raise ValueError('Non-finite test reranker predictions')
    return primary, alternative


def score_test_shared(batch_size):
    run = HERE / 'predict_test'
    base = HERE / 'bge'
    tuned = HERE / 'adapted_bge/bge'
    rows = pd.read_csv(run / 'test_passages.csv', keep_default_na=False)
    shared_layer_check(base, tuned, 20)
    tokenizer, original = load_cross(base)
    _, adapted = load_cross(tuned)
    sample = rows.iloc[:192]
    raw_reference = pair_scores(sample, original, tokenizer, batch_size)
    alt_reference = pair_scores(sample, adapted, tokenizer, batch_size)
    raw, alternative = shared_pair_scores(sample, original, adapted, tokenizer, batch_size)
    mask = sample.IsFirst.to_numpy(dtype=bool)
    error = max(np.max(np.abs(raw - raw_reference)), np.max(np.abs(alternative[mask] - alt_reference[mask])))
    if error > .02:
        raise ValueError(f'Shared inference differs from separate inference by {error:.5f}')
    print(f'Shared inference check: maximum absolute logit difference {error:.6f}', flush=True)
    started = perf_counter()
    early = rows.groupby('QueryId', sort=False).cumcount() < 12
    produced = {}
    for name in ('early', 'tail'):
        chosen = rows.loc[early if name == 'early' else ~early].reset_index(drop=True)
        alt = chosen.IsFirst.to_numpy(dtype=bool)
        base_file = run / f'bge_{name}.csv'
        alt_file = run / f'adapted_{name}.csv'
        if not (base_file.is_file() and alt_file.is_file()):
            print(f'{name}: scoring {len(chosen):,} BGE pairs including {alt.sum():,} adapted pairs', flush=True)
            raw, alternate = shared_pair_scores(chosen, original, adapted, tokenizer, batch_size)
            save_csv(chosen[['ObjectId']].assign(Prediction=raw), base_file)
            save_csv(chosen.loc[alt, ['ObjectId']].assign(Prediction=alternate[alt]), alt_file)
        base_scores, alt_scores = pd.read_csv(base_file), pd.read_csv(alt_file)
        if not base_scores.ObjectId.equals(chosen.ObjectId) or not alt_scores.ObjectId.equals(chosen.loc[alt,'ObjectId'].reset_index(drop=True)):
            raise ValueError(f'Cached BGE predictions do not match {name} candidates')
        produced[name] = base_scores, alt_scores
    full_order = rows[['ObjectId']]
    alt_order = rows.loc[rows.IsFirst, ['ObjectId']]
    base = full_order.merge(pd.concat([x[0] for x in produced.values()]), on='ObjectId', validate='one_to_one', sort=False)
    alt = alt_order.merge(pd.concat([x[1] for x in produced.values()]), on='ObjectId', validate='one_to_one', sort=False)
    if len(base) != len(full_order) or len(alt) != len(alt_order):
        raise ValueError('Missing BGE predictions after joining stages')
    save_csv(base, run / 'bge_test.csv')
    save_csv(alt, run / 'adapted_test.csv')
    print(f'Both test rerankers complete in {perf_counter() - started:.1f} s', flush=True)


def score_lists(texts, reranker, batch_size=6, checkpoint=None, cross_features=False):
    import mlx.core as mx
    from rerank import _EMBED_TOKEN_ID, _RERANK_TOKEN_ID, _format_prompt

    predictions = np.full(len(texts), np.nan, dtype=np.float32)
    features = None
    if cross_features and checkpoint is not None:
        raise ValueError('Projected features use a separate checkpoint')
    if checkpoint is not None:
        columns = [name for name in ('ObjectId', 'QueryId', 'DocumentId') if name in texts]
        row_hashes = pd.util.hash_pandas_object(texts[columns], index=False).to_numpy()
        if checkpoint.exists():
            with np.load(checkpoint, allow_pickle=False) as saved:
                if not np.array_equal(saved['ids'], row_hashes):
                    raise ValueError('The Jina checkpoint has different candidate IDs')
                predictions = saved['scores'].copy()
    blocks = []
    for _, group in texts.groupby('QueryId', sort=False):
        indexes = group.index.to_numpy()
        query = group.Query.iloc[0]
        docs = group.Passage.tolist()
        clipped, _, parts = reranker._make_blocks(query, docs)
        if len(parts) != 1:
            if cross_features:
                raise ValueError('Feature extraction requires one block per query')
            items = reranker.rerank(query, docs)
            if len(items) != len(indexes):
                raise ValueError('Unscored candidates in a listwise block')
            for item in items:
                predictions[indexes[item['index']]] = item['relevance_score']
            continue
        tokens = np.asarray(reranker._tokenize_prompt(_format_prompt(clipped, parts[0])), dtype=np.int32)
        docs_at = np.flatnonzero(tokens == _EMBED_TOKEN_ID)
        query_at = np.flatnonzero(tokens == _RERANK_TOKEN_ID)
        if len(query_at) != 2 or len(docs_at) != len(indexes):
            raise ValueError('Missing reranker markers')
        # Промпт можно обрезать после последнего маркера запроса
        blocks.append((tokens[:query_at[1] + 1], docs_at, query_at[1], indexes))
    blocks.sort(key=lambda query: len(query[0]))
    started = perf_counter()
    for offset in range(0, len(blocks), batch_size):
        current = blocks[offset:offset + batch_size]
        if all(np.isfinite(predictions[indexes]).all() for _, _, _, indexes in current):
            continue
        lengths = [len(tokens) for tokens, _, _, _ in current]
        max_docs = max(len(docs) for _, docs, _, _ in current)
        packed = np.zeros((len(current), max(lengths)), dtype=np.int32)
        positions = np.zeros((len(current), max_docs + 1), dtype=np.int32)
        for i, (tokens, docs, query, _) in enumerate(current):
            packed[i, :len(tokens)] = tokens
            positions[i, :len(docs)] = docs
            positions[i, -1] = query
        # Паддинг справа, после нужных позиций
        hidden = reranker.model(mx.array(packed))
        selected = hidden[mx.arange(len(current))[:, None], mx.array(positions)]
        projected = np.asarray(reranker.model.projector(selected).astype(mx.float32))
        if cross_features and features is None:
            features = np.empty((len(texts), projected.shape[-1]), dtype=np.float32)
        for i, (_, docs, _, indexes) in enumerate(current):
            doc_vectors = projected[i, :len(docs)]
            query_vector = projected[i, -1]
            scale = np.linalg.norm(doc_vectors, axis=1) * np.linalg.norm(query_vector)
            predictions[indexes] = (doc_vectors @ query_vector) / scale
            if cross_features:
                features[indexes] = doc_vectors * query_vector / scale[:, None]
        if (offset // batch_size + 1) % 20 == 0:
            finished = offset + len(current)
            seconds = perf_counter() - started
            print(f'Jina: {finished:,}/{len(blocks):,} queries in {seconds:.1f} s', flush=True)
            if checkpoint is not None:
                temporary = checkpoint.with_suffix('.tmp')
                with temporary.open('wb') as stream:
                    np.savez(stream, ids=row_hashes, scores=predictions)
                temporary.replace(checkpoint)
    if not np.isfinite(predictions).all():
        raise ValueError('Non-finite listwise predictions')
    if cross_features:
        if not np.isfinite(features).all() or not np.allclose(features.sum(1), predictions, atol=1e-6):
            raise ValueError('Projected features do not reproduce the original scores')
        return predictions, features
    return predictions
