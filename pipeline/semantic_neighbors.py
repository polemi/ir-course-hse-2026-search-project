import numpy as np
import pandas as pd
from embedding_features import candidates, embeddings, features, load_encoder
from gain_ndcg import model_gains
from jina_wide import EXPERIMENT
from neighbor_inputs import joint_features
from neighbor_margin import LEVELS, load_queries
from first_stages import RUN
from candidate_lists import ranking_pairs
from ranking_features import HERE, fuse_scores
from metrics import query_split
from solution import save_csv


def reference_data(train, hosts, runtime, encoder='user2', embed=embeddings, prefix='search_query: '):
    fitting, _ = query_split(train, seed=42)
    history = fitting[['QueryId', 'DocumentId', 'Label']].merge(hosts, on='DocumentId', how='left',
                                                               validate='many_to_one')
    history['Gain'] = np.exp2(history.Label) - 1
    history['Good'] = (history.Label >= 2).astype(float)
    labels = ['Gain', 'Good']
    # У разных запросов разный средний уровень оценок
    history[labels] -= history.groupby('QueryId', sort=False)[labels].transform('mean')
    records = {level: {} for level in LEVELS}
    for level in LEVELS:
        rows = history.loc[history[level].notna() & history[level].ne('')]
        averages = rows.groupby(['QueryId', level], sort=False)[labels].mean().reset_index()
        for q, key, gain, good in averages.itertuples(index=False, name=None):
            records[level].setdefault(q, {})[key] = (gain, good)
    ids = fitting.QueryId.drop_duplicates().to_numpy()
    suffix = '' if encoder == 'user2' else f'_{encoder}'
    cached = EXPERIMENT / f'semantic_training_queries{suffix}.npz'
    if cached.exists():
        with np.load(cached, allow_pickle=False) as archive:
            if not np.array_equal(ids, archive['ids']):
                raise ValueError('Different training query split')
            matrix = archive['matrix']
    else:
        queries = load_queries('train').reindex(ids).fillna('')
        matrix = embed(runtime, prefix + queries, 48, 96)
        temporary = cached.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            np.savez(stream, ids=ids, matrix=matrix)
        temporary.replace(cached)
    return records, ids, matrix


def score(parts, train, device, encoder='user2', loader=load_encoder, embed=embeddings, prefix='search_query: ',
          minimum=.55, shrinkage=.6, reference_encoder=None):
    suffix = '' if encoder == 'user2' else f'_{encoder}'
    pending = [part for part in parts if not (EXPERIMENT / f'{part}_semantic_neighbors{suffix}.csv').exists()]
    if not pending:
        return
    runtime = loader(device, encoder)
    hosts = pd.read_csv(HERE / 'train_document_hosts.csv.gz', keep_default_na=False)
    records, fitting_ids, fitting_matrix = reference_data(train, hosts, runtime, reference_encoder or encoder, embed, prefix)
    for part in pending:
        pairs, keys, _, positions = candidates(part)
        target = pairs.iloc[positions][keys].reset_index(drop=True)
        domains = pd.read_csv(RUN / 'test_hosts.csv', keep_default_na=False) if part == 'test' else hosts
        linked = target.merge(domains, on='DocumentId', how='left', validate='many_to_one').fillna('')
        groups = list(linked.groupby('QueryId', sort=False).indices.items())
        ids = np.array([qid for qid, _ in groups])
        texts = load_queries('eval' if part == 'test' else 'train').reindex(ids).fillna('')
        matrix = embed(runtime, prefix + texts, 48, 96)
        result = np.zeros((len(linked), 3 * len(LEVELS)))
        for start in range(0, len(groups), 128):
            similarity = matrix[start:start + 128] @ fitting_matrix.T
            relevant = np.argpartition(similarity, -64, axis=1)[:, -64:]
            for offset, (qid, indices) in enumerate(groups[start:start + 128]):
                matches = relevant[offset]
                closeness = similarity[offset, matches]
                keep = closeness >= minimum
                queries = fitting_ids[matches[keep]]
                if qid in queries:
                    raise ValueError('A held-out query contributes its own labels')
                weights = closeness[keep] ** 5
                for position, level in enumerate(LEVELS):
                    source = [records[level].get(q, {}) for q in queries]
                    for index, key in zip(indices, linked[level].iloc[indices]):
                        known = [(w, row[key]) for w, row in zip(weights, source) if key in row]
                        if not known:
                            continue
                        # При слабых совпадениях оценка ближе к нулю
                        mass = sum(w for w, _ in known)
                        gain = sum(w * means[0] for w, means in known) / (mass + shrinkage)
                        good = sum(w * means[1] for w, means in known) / (mass + shrinkage)
                        result[index, 3 * position:3 * position + 3] = mass, gain, good
        columns = [f'semantic_{level}_{stat}' for level in LEVELS for stat in ('support', 'gain', 'good')]
        scores = pd.DataFrame(result, columns=columns)
        print(f'{part}: similarity priors populated {scores.filter(like="_support").gt(0).mean().round(3).to_dict()}', flush=True)
        save_csv(pd.concat([target, scores], axis=1), EXPERIMENT / f'{part}_semantic_neighbors{suffix}.csv')


def design(part):
    pairs, keys, anchor, positions = candidates(part)
    rows, dense, _ = features(part)
    joint = joint_features(part, rows, dense)
    source = pd.read_csv(EXPERIMENT / f'{part}_semantic_neighbors.csv', float_precision='round_trip')
    additional = rows[keys].merge(source, on=keys, how='left', validate='one_to_one').drop(columns=keys)
    if additional.isna().any().any():
        raise ValueError('Missing semantic prior')
    return pairs, keys, anchor, positions, rows, joint, pd.concat([joint, additional], axis=1)


def fit_on(fitting, checked):
    pairs, keys, anchor, positions, rows, joint, semantic = checked
    training = pd.concat([source[4] for source in fitting], ignore_index=True)
    labels = pd.concat([source[0] for source in fitting], ignore_index=True)
    signals = []
    for variant, target in [(5, joint), (6, semantic)]:
        matrix = pd.concat([source[variant] for source in fitting], ignore_index=True)
        signals.append(model_gains(training, matrix, labels, rows, target, ('plain',))['plain'])
    old, new = signals
    choices = {
        'previous': (old, .38),
        'semantic': (new, .38),
        'context_smooth': (.4 * old + .6 * new, .45),
    }
    return {name: fuse_scores(ranking_pairs(pairs), anchor, positions, values, weight)
            for name, (values, weight) in choices.items()}
