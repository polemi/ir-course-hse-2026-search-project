from __future__ import annotations
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd


_WORDS = re.compile(r'[^\W_]+', re.UNICODE)


_STOP = set('как для что где мне это если можно когда или чтобы они был была при его том почему чем кто про'.split())


_CHUNK = 640


_STEP = 320


_BODY_LIMIT = 28000


def _queries(data_dir: Path, query_ids: set[int]) -> dict[int, str]:
    result = {}
    for filename in ('vkmarco-doctrain-queries.tsv', 'vkmarco-doceval-queries.tsv'):
        path = data_dir / filename
        if not path.is_file():
            continue
        with path.open(encoding='utf-8-sig') as source:
            for line in source:
                key, tab, query = line.partition('\t')
                if tab and key.isdecimal() and int(key) in query_ids:
                    result[int(key)] = query.strip()
    missing = query_ids.difference(result)
    if missing:
        raise ValueError(f'No query text for {len(missing)} IDs, e.g. {min(missing)}')
    return result


def _keyword_pattern(query: str) -> re.Pattern | None:
    terms = set(_WORDS.findall(query.lower())) - _STOP
    prefixes = sorted({term[:5] for term in terms if len(term) >= 3}, key=lambda p: (-len(p), p))
    if not prefixes:
        return None
    return re.compile(r'\b(' + '|'.join(map(re.escape, prefixes)) + r')\w*', re.IGNORECASE)


def _passage(title: str, body: str, keywords: re.Pattern | None) -> str:
    anchor = 0
    if keywords is not None and len(body) > _CHUNK:
        hits = defaultdict(set)
        for match in keywords.finditer(body, 0, _BODY_LIMIT):
            bucket = match.start() // _STEP
            hit = match.group(1).lower()
            hits[bucket].add(hit)
            if bucket:
                hits[bucket - 1].add(hit)
        if hits:
            anchor = _STEP * max(hits, key=lambda bucket: (len(hits[bucket]), -bucket))
            if anchor and not body[anchor - 1].isspace():
                next_space = body.find(' ', anchor, anchor + 32)
                if next_space >= 0:
                    anchor = next_space + 1
    snippet = body[anchor:anchor + _CHUNK].strip()
    return '\n'.join(part for part in (title[:200], snippet) if part)


def _texts(
    data_dir: Path,
    query_ids: list[int],
    document_ids: list[str],
    passage_mode: str,
) -> tuple[list[str], list[str]]:
    queries = _queries(data_dir, set(query_ids))
    keywords = {key: _keyword_pattern(query) for key, query in queries.items()} if passage_mode == 'query' else {}
    pending = defaultdict(list)
    for i, doc_id in enumerate(document_ids):
        pending[doc_id.encode('utf-8')].append(i)

    passages = [''] * len(document_ids)
    with (data_dir / 'vkmarco-docs.tsv').open('rb', buffering=4 << 20) as corpus:
        for line in corpus:
            separator = line.find(b'\t', 0, 80)
            if separator < 0:
                continue
            indexes = pending.pop(line[:separator], None)
            if indexes is None:
                continue
            _, tab, text = line[separator + 1:].partition(b'\t')  # URL
            title, _, body = text.partition(b'\t') if tab else (b'', b'', b'')
            title_text = title[:1000].decode('utf-8', 'replace').strip()
            body_text = body[:4 * _BODY_LIMIT].decode('utf-8', 'replace')[:_BODY_LIMIT].strip()
            for i in indexes:
                passages[i] = _passage(title_text, body_text, keywords.get(query_ids[i]))
            if not pending:
                break

    if pending:
        example = next(iter(pending)).decode('utf-8')
        raise ValueError(f'No document text for {len(pending)} IDs, e.g. {example}')
    return [queries[key] for key in query_ids], passages


def _ordered_candidates(pairs: pd.DataFrame, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(scores, dtype=float)
    if values.shape != (len(pairs),) or not np.isfinite(values).all():
        raise ValueError('Expected one finite base score per candidate')
    query = pairs['QueryId'].to_numpy()
    tie = pairs['ObjectId'].to_numpy() if 'ObjectId' in pairs else pairs['DocumentId'].to_numpy()
    order = np.lexsort((tie, -values, query))
    if not len(order):
        return order, order.copy()
    boundaries = np.r_[0, np.flatnonzero(query[order][1:] != query[order][:-1]) + 1, len(order)]
    ranks = np.arange(len(order)) - np.repeat(boundaries[:-1], np.diff(boundaries))
    return order, ranks


def top_indices(pairs: pd.DataFrame, base_scores: np.ndarray, top_k: int) -> np.ndarray:
    """Select the first top_k candidates per query in descending base-score order."""
    if top_k < 1:
        raise ValueError('top_k must be positive')
    order, ranks = _ordered_candidates(pairs, base_scores)
    return order[ranks < top_k]


def _standardize(values: np.ndarray) -> np.ndarray:
    scale = values.std()
    return (values - values.mean()) / scale if scale > 1e-10 else np.zeros_like(values)


def fuse_scores(
    pairs: pd.DataFrame,
    base_scores: np.ndarray,
    shortlist: np.ndarray,
    neural_scores: np.ndarray,
    weight: float,
) -> np.ndarray:
    """Mix scores for a shortlist from top_indices and preserve the original order of the tail."""
    if not 0 <= weight <= 1:
        raise ValueError('weight must be in [0, 1]')
    base_scores = np.asarray(base_scores, dtype=float)
    shortlist = np.asarray(shortlist, dtype=int)
    neural_scores = np.asarray(neural_scores, dtype=float)
    if shortlist.shape != neural_scores.shape or not np.isfinite(neural_scores).all():
        raise ValueError('Shortlist and finite neural scores must have the same shape')
    order, ranks = _ordered_candidates(pairs, base_scores)
    result = np.empty(len(pairs), dtype=float)
    result[order] = -ranks
    if not shortlist.size or not weight:
        return result

    query = pairs['QueryId'].to_numpy()[shortlist]
    boundaries = np.r_[0, np.flatnonzero(query[1:] != query[:-1]) + 1, len(shortlist)]
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        indexes = shortlist[left:right]
        base = _standardize(base_scores[indexes])
        neural = _standardize(neural_scores[left:right])
        blend = (1 - weight) * base + weight * neural
        sorted_idx = indexes[np.argsort(-blend, kind='stable')]
        result[sorted_idx] = -np.arange(len(indexes))
    return result
