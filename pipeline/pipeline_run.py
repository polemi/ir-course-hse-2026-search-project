import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
import pandas as pd

from paths import DATA, HERE, WORK
from solution import RANKER, save_csv


PARTS = ('fresh', 'reserve', 'test')


def build_first_pass(train):
    from metrics import query_split
    from ranker import fit_ranker, predict_ranker

    path = WORK / 'validation-42/query-scores.csv'
    if path.is_file():
        return
    fitting, validation = query_split(train, seed=42)
    model = fit_ranker(fitting, **RANKER, threads=8)
    scores = predict_ranker(model, validation, threads=8)
    columns = ['QueryId', 'DocumentId', 'Label', 'bm25f']
    save_csv(validation[columns].assign(Score=scores), path)


def score_bge(texts, model, path):
    from query_data import KEYS, score

    if not path.is_file():
        save_csv(texts[KEYS].assign(Prediction=score(texts, model, 3, 'mps')), path)
    return pd.read_csv(path)


def prepare_bge(train):
    from adapt import train as tune_bge
    from query_data import KEYS, get_passages, load_split
    from more_stage import preparation
    from first_stages import RUN, fit_second_stage, prepare_test

    build_first_pass(train)
    if not (RUN / 'initial_test.csv').is_file():
        prepare_test()
    texts = get_passages(DATA, load_split('fit')[1], 'fit')
    score_bge(texts, HERE / 'bge', HERE / 'bge_fit_scores.csv')
    if not (HERE / 'adapted_bge/bge/model.safetensors').is_file():
        options = Namespace(base='bge', subset='fit', queries=720, size=6, batch_queries=4,
                            device='mps', threads=3, layers=4, lr=8e-6)
        tune_bge(options)
    if not (RUN / 'second_stage_ready').is_file():
        preparation(DATA)
        samples = pd.read_csv(HERE / 'extra_stage_passages.csv.gz', keep_default_na=False)
        score_bge(samples[KEYS + ['Query', 'Passage']], HERE / 'bge', HERE / 'extra_stage_bge.csv')
        fit_second_stage()


def score_first_lists(train, test, hosts):
    from query_data import KEYS, _texts, load_split, top_indices
    from jina_blend import CACHE, cached_jina, reserve_pairs, reserve_stage, select_texts
    from first_stages import RUN, TEST_KEYS, anchor, rerank_bge
    from jina_model import get_listwise_model, score_listwise
    from neural_inference import score_lists, score_test_shared

    _, pairs = load_split('fresh')
    positions = top_indices(pairs, pairs.Score.to_numpy(), 38)
    candidates = pairs.iloc[positions].reset_index(drop=True)
    passages = HERE / 'fresh38_passages.csv.gz'
    if not passages.is_file():
        queries, texts = _texts(DATA, candidates.QueryId.tolist(), candidates.DocumentId.tolist(), 'query')
        save_csv(candidates[KEYS].assign(Query=queries, Passage=texts), passages)
    texts = pd.read_csv(passages, keep_default_na=False)
    base = score_bge(texts, HERE / 'bge', HERE / 'fresh38_bge.csv')
    top_twenty = pairs.iloc[top_indices(pairs, pairs.Score.to_numpy(), 20)][KEYS]
    first = candidates[KEYS].merge(top_twenty.assign(first=True), on=KEYS, how='left', validate='one_to_one')
    first = first['first'].notna().to_numpy()
    tuned = score_bge(texts.loc[first], HERE / 'adapted_bge/bge', HERE / 'fresh20_adapted_bge.csv')
    stage_path = HERE / 'more_stage_fresh_scores.csv'
    if not stage_path.is_file():
        scores = rerank_bge(candidates.assign(IsFirst=first), train.drop(columns='Label'), hosts,
                            base.Prediction.to_numpy(), tuned.Prediction.to_numpy(), KEYS)
        save_csv(scores, stage_path)
    fresh_scores = anchor(pairs, pd.read_csv(stage_path))
    fresh_texts = select_texts(pairs, fresh_scores, 12, texts, KEYS)
    fresh_jina = HERE / 'fresh_jina_scores.csv'
    if not fresh_jina.is_file():
        save_csv(fresh_texts[KEYS].assign(Prediction=score_listwise(fresh_texts, get_listwise_model())), fresh_jina)
    cached_jina(fresh_texts, 'development_reverse', KEYS, reverse=True)

    reserve = reserve_pairs()
    reserve_scores = anchor(reserve, reserve_stage(reserve))
    reserve_texts = pd.read_csv(CACHE / 'reserve_passages.csv', keep_default_na=False)
    reserve_top = select_texts(reserve, reserve_scores, 12, reserve_texts, KEYS)
    cached_jina(reserve_top, 'reserve_forward', KEYS)
    cached_jina(reserve_top, 'reserve_reverse', KEYS, reverse=True)

    if not (RUN / 'bge_test.csv').is_file() or not (RUN / 'adapted_test.csv').is_file():
        score_test_shared(64)
    test_hosts = pd.read_csv(RUN / 'test_hosts.csv', keep_default_na=False)
    test_pairs = pd.read_csv(RUN / 'initial_test.csv')
    test_texts = pd.read_csv(RUN / 'test_passages.csv', keep_default_na=False)
    stage_path = RUN / 'stage_test.csv'
    if not stage_path.is_file():
        bge = pd.read_csv(RUN / 'bge_test.csv')
        selected = pd.read_csv(RUN / 'adapted_test.csv')
        ordered = rerank_bge(test_texts, test, test_hosts, bge.Prediction.to_numpy(), selected.Prediction.to_numpy(), TEST_KEYS)
        save_csv(ordered, stage_path)
    test_scores = anchor(test_pairs, pd.read_csv(stage_path))
    test_top = select_texts(test_pairs, test_scores, 12, test_texts, TEST_KEYS)
    if not (RUN / 'jina_test.csv').is_file():
        prediction = score_lists(test_top, get_listwise_model(), batch_size=12)
        save_csv(test_top[TEST_KEYS].assign(Prediction=prediction), RUN / 'jina_test.csv')
    cached_jina(test_top, 'test_reverse', TEST_KEYS, reverse=True)


def score_gte():
    from jina_wide import EXPERIMENT

    if all((EXPERIMENT / f'{part}_wide_scores.csv').is_file() for part in PARTS):
        return
    packages = EXPERIMENT / 'packages'
    if not (packages / 'transformers').is_dir():
        raise RuntimeError(f'Установите зависимости GTE из requirements-gte.txt в {packages}')
    directory = Path(__file__).resolve().parent
    env = os.environ | {'PYTHONPATH': os.pathsep.join(map(str, (directory.parent, directory)))}
    # У GTE своя версия Transformers
    subprocess.run([sys.executable, '-c', "from wide_context import score; score(('fresh', 'reserve', 'test'), 24)"],
                   check=True, env=env)


def prepare_reranking(train, test):
    import torch

    from embedding_features import load_encoder, score as dense_score
    from domains import match_domains
    from jina_blend import CACHE, RUN
    from jina_wide import EXPERIMENT, score as score_lists
    from nemotron_rank import score as score_nemotron
    from neighbor_margin import neighbor_features
    from candidate_lists import prepare as prepare_margin
    from semantic_neighbors import score as semantic_score
    from ranking_features import read_blocks
    from weights import download_weights

    last_stage = ('margin_anchor', 'dense_margin', 'neighbor_features', 'semantic_neighbors')
    if all((EXPERIMENT / f'{part}_{name}.csv').is_file() for part in PARTS for name in last_stage):
        return
    if not torch.backends.mps.is_available():
        raise RuntimeError('Для расчёта нейросетевых признаков требуется macOS на Apple Silicon с MPS')
    for path in (HERE, CACHE, RUN, EXPERIMENT):
        path.mkdir(parents=True, exist_ok=True)
    download_weights()
    prepare_bge(train)
    hosts = match_domains(DATA, train.DocumentId.unique())
    score_first_lists(train, test, hosts)
    score_nemotron(PARTS, use_mlx=True)
    score_gte()
    score_lists(PARTS)
    prepare_margin(PARTS)
    test_hosts = pd.read_csv(RUN / 'test_hosts.csv', keep_default_na=False)
    blocks = {part: read_blocks(part) for part in PARTS}
    targets = [(part, block[0], test_hosts if part == 'test' else hosts, block[-1]) for part, block in blocks.items()]
    neighbor_features(train, hosts, targets)
    runtime = load_encoder('mps')
    for part in PARTS:
        dense_score(part, runtime)
    del runtime
    torch.mps.empty_cache()
    semantic_score(PARTS, train, 'cpu')


def rank():
    from first_stages import read_features
    from semantic_neighbors import design, fit_on

    train, test = read_features()
    prepare_reranking(train, test)
    fitting = [design(part) for part in PARTS[:2]]
    target = design('test')
    return target[0], fit_on(fitting, target)['context_smooth']
