import csv
import re
from collections import Counter
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from jina_wide import EXPERIMENT
from ranking_features import DATA
from metrics import query_split
from solution import save_csv


LEVELS = ('DocumentId', 'Host', 'Domain')


def load_queries(split):
    return pd.read_csv(DATA / f'vkmarco-doc{split}-queries.tsv', sep='\t', header=None,
                       names=['QueryId', 'Query'], keep_default_na=False, quoting=csv.QUOTE_NONE).set_index('QueryId').Query


def ngrams(text):
    words = [f' {word} ' for word in re.findall(r'\w+', text.lower().replace('ё', 'е'))]
    return Counter(word[start:start + size] for word in words for size in (3, 4, 5)
                   for start in range(len(word) - size + 1))


def tfidf(rows, lexicon, idf):
    indices, values, stops = [], [], [0]
    for row in rows:
        retained = [(lexicon[term], value) for term, value in row.items() if term in lexicon]
        columns = np.asarray([item[0] for item in retained], dtype=np.int32)
        weight = (1 + np.log([item[1] for item in retained])) * idf[columns]
        norm = np.linalg.norm(weight)
        if norm > 0:
            indices.extend(columns)
            values.extend(weight / norm)
        stops.append(len(indices))
    return csr_matrix((np.asarray(values, dtype=np.float32), indices, stops), shape=(len(rows), len(lexicon)))


def neighbor_features(train, source_hosts, targets):
    fitting, _ = query_split(train, seed=42)
    history = fitting[['QueryId', 'DocumentId', 'Label']].merge(
        source_hosts, on='DocumentId', how='left', validate='many_to_one'
    ).fillna({'Host': '', 'Domain': ''})
    history['Gain'] = np.exp2(history.Label) - 1
    history['Good'] = (history.Label >= 2).astype(float)
    columns = ['Gain', 'Good']
    history[columns] -= history.groupby('QueryId', sort=False)[columns].transform('mean')
    records = {level: {} for level in LEVELS}
    for level in LEVELS:
        rows = history.loc[history[level].ne('')].groupby(['QueryId', level], sort=False)[columns].mean()
        for q, key, gain, good in rows.reset_index().itertuples(index=False, name=None):
            records[level].setdefault(q, {})[key] = (gain, good)
    qids = fitting.QueryId.drop_duplicates().to_numpy()
    query = load_queries('train')
    terms = [ngrams(text) for text in query.reindex(qids).fillna('')]
    frequencies = Counter(term for row in terms for term in row)
    kept = {term: count for term, count in frequencies.items() if count >= 2}
    lexicon = {term: index for index, term in enumerate(kept)}
    idf = 1 + np.log((1 + len(terms)) / (1 + np.asarray(list(kept.values()))))
    dictionaries = tfidf(terms, lexicon, idf).T.tocsr()

    for name, candidates, hosts, keys in targets:
        cache = EXPERIMENT / f'{name}_neighbor_features.csv'
        if cache.exists():
            continue
        texts = load_queries('eval') if name == 'test' else query
        linked = candidates.merge(hosts, on='DocumentId', how='left', validate='many_to_one').fillna(
            {'Host': '', 'Domain': ''}
        )
        groups = list(linked.groupby('QueryId', sort=False).indices.items())
        data = np.zeros((len(linked), 3 * len(LEVELS)))
        for start in range(0, len(groups), 128):
            batch = groups[start:start + 128]
            with_texts = [q for q, _ in batch]
            gram_counts = [ngrams(text) for text in texts.reindex(with_texts).fillna('')]
            scores = (tfidf(gram_counts, lexicon, idf) @ dictionaries).tocsr()
            for offset, (q, indices) in enumerate(batch):
                row = scores.getrow(offset)
                keep = np.argsort(row.data)[-48:]
                proximity = row.data[keep]
                use = proximity >= .22
                weights = proximity[use] ** 2
                similar = qids[row.indices[keep][use]]
                if q in similar:
                    raise ValueError('A held-out query contributes its own labels')
                for position, level in enumerate(LEVELS):
                    query_records = [records[level].get(qid, {}) for qid in similar]
                    for index, key in zip(indices, linked[level].iloc[indices]):
                        matches = [(weight, items[key]) for weight, items in zip(weights, query_records) if key in items]
                        if matches:
                            mass = sum(weight for weight, _ in matches)
                            residual = sum(weight * vals[0] for weight, vals in matches) / (mass + .6)
                            good = sum(weight * vals[1] for weight, vals in matches) / (mass + .6)
                            data[index, 3 * position:3 * position + 3] = mass, residual, good
        names = [f'neighbor_{level}_{stat}' for level in LEVELS for stat in ('support', 'gain', 'good')]
        added = pd.DataFrame(data, columns=names)
        coverage = added.filter(like='_support').gt(0).mean().round(3).to_dict()
        save_csv(pd.concat([linked[keys], added], axis=1), cache)
        print(f'{name}: matching training query and candidate share {coverage}', flush=True)
