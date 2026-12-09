import numpy as np
import pandas as pd
from query_data import HERE, KEYS
from metrics import query_split


def domain_names(url):
    raw = url.split(b'://', 1)[-1].lstrip(b'/')
    host = raw.split(b'/', 1)[0].split(b'?', 1)[0].rsplit(b'@', 1)[-1].split(b':', 1)[0]
    host = host.decode('utf-8', 'replace').lower().strip('.').removeprefix('www.')
    labels = host.split('.')
    tail = '.'.join(labels[-2:])
    return host, '.'.join(labels[-3:]) if tail in {'co.uk', 'com.au', 'com.ru', 'co.jp', 'com.ua', 'com.cn'} else tail


def match_domains(data, documents):
    path = HERE / 'train_document_hosts.csv.gz'
    if path.exists():
        cached = pd.read_csv(path, keep_default_na=False)
        if set(cached.DocumentId) == set(documents):
            return cached
    pending = {doc.encode('utf-8') for doc in documents}
    found = []
    with (data / 'vkmarco-docs.tsv').open('rb', buffering=4 << 20) as corpus:
        for line in corpus:
            first = line.find(b'\t', 0, 80)
            if first < 0 or line[:first] not in pending:
                continue
            doc = line[:first]
            pending.remove(doc)
            host, domain = domain_names(line[first + 1:].split(b'\t', 1)[0])
            found.append((doc.decode('utf-8'), host, domain))
            if not pending:
                break
    if pending:
        raise ValueError(f'Document URLs missing for {len(pending)} candidates')
    result = pd.DataFrame(found, columns=['DocumentId', 'Host', 'Domain'])
    result.to_csv(path, index=False)
    return result


def fit_domain_priors(lexical, hosts, omitted_queries=()):
    training, _ = query_split(lexical, seed=42)
    if len(omitted_queries):
        training = training.loc[~training.QueryId.isin(omitted_queries)]
    pairs = training[KEYS + ['Label']].merge(hosts, on='DocumentId', how='left', validate='many_to_one')
    pairs['good'] = (pairs.Label >= 2).astype(float)
    pairs['strong'] = (pairs.Label == 3).astype(float)
    columns = ['Label', 'good', 'strong']
    groups = pairs.groupby('QueryId', sort=False)
    residual = pairs[columns] - groups[columns].transform('mean')
    pairs[columns] = residual
    priors = {}
    for level in ('Host', 'Domain'):
        within_query = pairs.groupby([level, 'QueryId'], sort=False)[columns].mean()
        summaries = within_query.groupby(level)[columns].agg(['size', 'sum'])
        count = summaries[('Label', 'size')]
        result = {f'{level}_support': np.log1p(count)}
        for column in columns:
            for shrinkage in (12, 45):
                result[f'{level}_{column}_residual_{shrinkage}'] = summaries[column]['sum'] / (count + shrinkage)
        priors[level] = pd.DataFrame(result)
    return priors


def add_priors(candidates, values, hosts, priors):
    linked = candidates[KEYS].merge(hosts, on='DocumentId', how='left', validate='many_to_one', sort=False)
    transformed = []
    for level, table in priors.items():
        mapped = linked[[level]].join(table, on=level).drop(columns=level).fillna(0)
        ranks = mapped.groupby(linked.QueryId, sort=False).rank(pct=True).add_suffix('_rank')
        transformed.extend([mapped, ranks])
    return pd.concat([values, *transformed], axis=1)
