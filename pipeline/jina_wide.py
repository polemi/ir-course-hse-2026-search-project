import json
from time import perf_counter
import numpy as np
import pandas as pd
from jina_blend import CACHE, HERE, RUN, select_texts
from ranking_features import EXPERIMENT, design, linear_score, read_blocks
from solution import save_csv


WIDTH = 20


PARTS = ('fresh', 'reserve')


FILES = {'fresh': HERE / 'fresh38_passages.csv.gz', 'reserve': CACHE / 'reserve_passages.csv',
         'test': RUN / 'test_passages.csv'}


def previous_model(fitting, checked, training, target):
    weight = .60
    target_rows = target[3]
    fit_rows = pd.concat([block[3] for _, block in fitting], ignore_index=True)
    learned = []
    for variant, mix in ((False, .60), ('adapted', .40)):
        fitted = [design(block, part, training, variant) for part, block in fitting]
        features = pd.concat([item[0] for item in fitted], ignore_index=True)
        reference = np.concatenate([item[2] for item in fitted])
        learned.append(linear_score((features, None, reference), fit_rows, checked[variant], target_rows, mix))
    return (1 - weight) * learned[0] + weight * learned[1]


def score(parts):
    if all((EXPERIMENT / f'{part}_jina20.csv').exists() for part in parts):
        return
    from jina_model import get_listwise_model
    from neural_inference import score_lists

    model = get_listwise_model()
    model.block_size = WIDTH
    model.max_doc_length = 104
    model.max_length = 3500
    for part in parts:
        output = EXPERIMENT / f'{part}_jina20.csv'
        if output.exists():
            continue
        data = read_blocks(part)
        pairs, scores, *_, keys = data
        passages = pd.read_csv(FILES[part], keep_default_na=False, usecols=keys + ['Query', 'Passage'])
        texts = select_texts(pairs, scores, WIDTH, passages, keys)
        print(f'{part}: {texts.QueryId.nunique():,} queries, {len(texts):,} passages for Jina', flush=True)
        batch_size = 12
        if part == 'test':
            groups = texts.QueryId.unique()
            reserve = groups[np.linspace(0, len(groups) - 1, num=48, dtype=int)]
            sample = texts.loc[texts.QueryId.isin(reserve)].reset_index(drop=True)
            started = perf_counter()
            original = score_lists(sample, model, batch_size=12)
            time_by_size = {12: perf_counter() - started}
            for candidate in (16, 24):
                started = perf_counter()
                measured = score_lists(sample, model, batch_size=candidate)
                seconds = perf_counter() - started
                error = np.max(np.abs(original - measured))
                if error <= .002:
                    time_by_size[candidate] = seconds
                print(f'Jina batch {candidate}: {seconds:.2f} s for {len(reserve)} queries, maximum error {error:.6f}', flush=True)
            batch_size = min(time_by_size, key=time_by_size.get)
            print(f'Test Jina batch size: {batch_size}', flush=True)
        result = score_lists(texts, model, batch_size=batch_size, checkpoint=output.with_suffix('.npz'))
        save_csv(texts[keys].assign(Prediction=result), output)
