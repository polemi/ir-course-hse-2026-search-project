import json
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from query_data import HERE, KEYS, WORK, _texts, load_split, top_indices
from features import build_features
from metrics import query_split


def examples(args):
    if args.subset == 'fit':
        _, official = load_split('fit')
        texts = pd.read_csv(HERE / 'fit_passages.csv.gz', keep_default_na=False)
        merged = texts.merge(official[KEYS + ['Label']], on=KEYS, how='left', validate='one_to_one')
        if merged.Label.isna().any():
            raise ValueError('Missing labels in training passages')
        return list(lists(merged, args.queries, args.size, 42))

    path = HERE / f'main_training_{args.queries}_{args.size}.csv.gz'
    if path.exists():
        cached = pd.read_csv(path, keep_default_na=False)
        return [rows for _, rows in cached.groupby('QueryId', sort=False)]
    data, _ = load_split('fit')
    lexical, _ = build_features(data, WORK / 'features', workers=4)
    train, _ = query_split(lexical, seed=42)
    indices = top_indices(train, train.bm25f.to_numpy(), 24)
    selected = pd.concat(lists(train.iloc[indices], args.queries, args.size, 20261206), ignore_index=True)
    queries, passages = _texts(data, selected.QueryId.tolist(), selected.DocumentId.tolist(), 'query')
    extracted = selected[KEYS + ['Label']].assign(Query=queries, Passage=passages)
    extracted.to_csv(path, index=False)
    return [rows for _, rows in extracted.groupby('QueryId', sort=False)]


def lists(frame, count, size, seed):
    rng = np.random.default_rng(seed)
    grouped = [group for _, group in frame.groupby('QueryId', sort=False)
               if len(group) >= size and group.Label.nunique() > 1]
    selections = rng.permutation(len(grouped))[:count]
    for index in selections:
        group = grouped[index]
        mixed = group.sample(frac=1, random_state=int(rng.integers(2**31 - 1)))
        diverse = mixed.drop_duplicates('Label')
        other = mixed.loc[~mixed.index.isin(diverse.index)]
        yield pd.concat([diverse, other]).iloc[:size]


def train(args):
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    original = {'small': WORK / 'neural/model', 'bge': HERE / 'bge', 'gte': HERE / 'gte_exp/model'}[args.base]
    tokenizer = AutoTokenizer.from_pretrained(original, local_files_only=True, trust_remote_code=False)
    model_options = {'reference_compile': False} if args.base == 'small' else {}
    if args.base == 'gte':
        model_options['dtype'] = torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(
        original, local_files_only=True, trust_remote_code=False,
        use_safetensors=True, attn_implementation='sdpa', **model_options,
    ).to(args.device)
    base = getattr(model, {'small': 'model', 'bge': 'roberta', 'gte': 'gte'}[args.base])
    layers = base.encoder.layer if args.base == 'bge' else base.layers
    base.embeddings.requires_grad_(False)
    for layer in layers[:-args.layers]:
        layer.requires_grad_(False)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=.01)
    used = examples(args)
    started = perf_counter()
    print(f'{len(used)} queries, {sum(parameter.numel() for parameter in trainable):,} trainable parameters', flush=True)
    model.train()
    losses = []
    for step, start in enumerate(range(0, len(used), args.batch_queries)):
        group_list = used[start:start + args.batch_queries]
        rows = pd.concat(group_list, ignore_index=True)
        tokens = tokenizer(rows.Query.tolist(), rows.Passage.tolist(), padding=True, truncation=True,
                           max_length=128, pad_to_multiple_of=16, return_tensors='pt').to(args.device)
        targets = torch.tensor(np.exp2(rows.Label.to_numpy(dtype=np.float32)) - 1, device=args.device).reshape(-1, args.size)
        targets = targets / targets.sum(dim=1, keepdim=True).clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        predicted = model(**tokens).logits.reshape(-1, args.size)
        loss = -(predicted.log_softmax(dim=1) * targets).sum(dim=1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if (step + 1) % 20 == 0:
            print(f'{min(start + args.batch_queries, len(used))}/{len(used)} queries, '
                  f'loss {np.mean(losses[-20:]):.3f}, {perf_counter() - started:.1f} s', flush=True)

    if not np.isfinite(losses).all():
        raise ValueError('Non-finite training loss')
    directory = {'small': 'adapted/model', 'bge': 'adapted_bge/bge', 'gte': 'gte_exp/adapted_model'}[args.base]
    if args.base == 'bge' and args.subset == 'main':
        directory = 'adapted_bge_large/bge'
    target = HERE / directory
    if args.base in ('bge', 'gte'):
        model = model.cpu().half()
    model.save_pretrained(target)
    tokenizer.save_pretrained(target)
    summary = dict(queries=len(used), documents_per_query=args.size, frozen_layers=len(layers) - args.layers,
                   learning_rate=args.lr, loss=float(np.mean(losses)), seconds=perf_counter() - started)
    print(json.dumps(summary), flush=True)
    (target.parent / 'training.json').write_text(json.dumps(summary, indent=2) + '\n')
