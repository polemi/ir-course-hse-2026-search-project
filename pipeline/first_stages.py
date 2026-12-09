from time import perf_counter
import pandas as pd
from query_data import HERE, KEYS, WORK, _texts, fuse_scores, top_indices, within_query_standardize
from domains import add_priors, domain_names, fit_domain_priors, match_domains
from features import build_features
from metrics import query_split
from more_stage import extra_training, renormalize
from ranker import augment_features, fit_ranker, predict_ranker
from second_stage import fit, prepare
from solution import RANKER, save_csv
from paths import DATA


RUN = HERE / 'predict_test'


WIDTH = 38


FIRST = 20


TEST_KEYS = ['ObjectId', *KEYS]


def read_features():
    return build_features(DATA, WORK / 'features', workers=8)


def add_test_hosts(candidates):
    keys = candidates.DocumentId.unique()
    expected = {key.encode('utf-8') for key in keys}
    found = []
    with (DATA / 'vkmarco-docs.tsv').open('rb', buffering=4 << 20) as corpus:
        for line in corpus:
            tab = line.find(b'\t', 0, 80)
            key = line[:tab] if tab >= 0 else None
            if key not in expected:
                continue
            expected.remove(key)
            host, domain = domain_names(line[tab + 1:].split(b'\t', 1)[0])
            found.append((key.decode('utf-8'), host, domain))
            if not expected:
                break
    if expected:
        raise ValueError(f'Test URLs missing for {len(expected)} documents')
    return pd.DataFrame(found, columns=['DocumentId', 'Host', 'Domain'])


def prepare_test():
    started = perf_counter()
    train, test = read_features()
    fitting, _ = query_split(train, seed=RANKER['seed'])
    model = fit_ranker(fitting, **RANKER, threads=8, verbose=150)
    prediction = predict_ranker(model, test, threads=8)
    all_test = test[TEST_KEYS].assign(Score=prediction)
    shortlist = top_indices(all_test, prediction, WIDTH)
    initial = top_indices(all_test, prediction, FIRST)
    candidates = all_test.iloc[shortlist].reset_index(drop=True)
    queries, docs = _texts(DATA, candidates.QueryId.tolist(), candidates.DocumentId.tolist(), 'query')
    rows = candidates.assign(IsFirst=candidates.ObjectId.isin(all_test.iloc[initial].ObjectId), Query=queries, Passage=docs)
    hosts = add_test_hosts(candidates)
    save_csv(all_test, RUN / 'initial_test.csv')
    save_csv(hosts, RUN / 'test_hosts.csv')
    save_csv(rows, RUN / 'test_passages.csv')
    print(f'{len(test):,} candidates, {len(rows):,} BGE passages, {rows.IsFirst.sum():,} adapted passages, {perf_counter() - started:.1f} s', flush=True)


def fit_second_stage():
    started = perf_counter()
    lexical_train, _ = read_features()
    hosts = match_domains(DATA, lexical_train.DocumentId.unique())
    unlabeled = lexical_train.drop(columns='Label')
    _, initial, _, _, original = prepare('fit', unlabeled, WIDTH)
    extra, adjusted = extra_training(unlabeled)
    if set(initial.QueryId) & set(extra.QueryId):
        raise ValueError('Overlap in second-stage training groups')
    prior = fit_domain_priors(lexical_train, hosts)
    prior_extra = fit_domain_priors(lexical_train, hosts, omitted_queries=extra.QueryId.unique())
    model_domain = fit(add_priors(initial, original['wide'], hosts, prior), initial, model_depth=5)
    fit_ensemble = pd.concat([add_priors(initial, original['wide'], hosts, prior_extra),
                              add_priors(extra, adjusted, hosts, prior_extra)], ignore_index=True)
    model_ensemble = fit(fit_ensemble, pd.concat([initial, extra], ignore_index=True), model_depth=6)
    model_domain.save_model(str(RUN / 'domain_ranker.cbm'))
    model_ensemble.save_model(str(RUN / 'extra_ranker.cbm'))
    for label, tables in [('domain', prior), ('extra', prior_extra)]:
        for key, table in tables.items():
            save_csv(table.reset_index(), RUN / f'{label}_prior_{key}.csv')
    (RUN / 'second_stage_ready').write_text('ready\n')
    print(f'Two second-stage models fitted in {perf_counter() - started:.1f} s', flush=True)


def load_rankers():
    from catboost import CatBoostRanker

    if not (RUN / 'second_stage_ready').is_file():
        fit_second_stage()
    model_domain = CatBoostRanker().load_model(str(RUN / 'domain_ranker.cbm'))
    model_ensemble = CatBoostRanker().load_model(str(RUN / 'extra_ranker.cbm'))
    prior, prior_extra = [
        {key: pd.read_csv(RUN / f'{label}_prior_{key}.csv', keep_default_na=False,
                          float_precision='round_trip').set_index(key)
         for key in ('Host', 'Domain')} for label in ('domain', 'extra')
    ]
    return model_domain, model_ensemble, prior, prior_extra


def rerank_bge(text, lexical, hosts, original, adapted, keys):
    model_domain, model_ensemble, prior, prior_extra = load_rankers()
    candidates = text[keys + ['Score']].merge(
        lexical, on=keys, how='left', validate='one_to_one', sort=False,
    )
    if candidates.bm25f.isna().any():
        raise ValueError('Text features do not match the candidate IDs')
    candidates['bge'] = original
    qids = candidates.QueryId.to_numpy()
    compact = renormalize(candidates[['Score', 'bm25f', 'bge']], qids)
    lexical = candidates.drop(columns=['Score', 'bge'])
    wide = pd.concat([compact, augment_features(lexical)], axis=1)
    domain_design = add_priors(candidates, wide, hosts, prior)
    extra_design = add_priors(candidates, wide, hosts, prior_extra)
    domain_design = domain_design.loc[:, model_domain.feature_names_]
    extra_design = extra_design.loc[:, model_ensemble.feature_names_]
    domain = within_query_standardize(model_domain.predict(domain_design, thread_count=4), qids)
    extra_signal = within_query_standardize(model_ensemble.predict(extra_design, thread_count=4), qids)
    bge_reference = .35 * compact.Score_z.to_numpy() + .65 * compact.bge_z.to_numpy()
    primary = .25 * within_query_standardize(bge_reference, qids) + .75 * domain
    first = text.IsFirst.to_numpy(dtype=bool)
    ordinary = within_query_standardize(candidates.bge.to_numpy()[first], qids[first])
    alternative = within_query_standardize(adapted, qids[first])
    primary[first] += .4 * (alternative - ordinary)
    mixed = .75 * within_query_standardize(primary, qids) + .25 * extra_signal
    return candidates[keys].assign(Prediction=mixed)


def anchor(all_test, ordered, width=WIDTH):
    base = all_test.Score.to_numpy()
    shortlist = top_indices(all_test, base, width)
    keys = TEST_KEYS if 'ObjectId' in all_test else KEYS
    if not all_test.iloc[shortlist][keys].reset_index(drop=True).equals(ordered[keys]):
        raise ValueError('Second stage does not match the first-stage candidates')
    baseline = fuse_scores(all_test, base, shortlist, ordered.Prediction.to_numpy(), 1)
    floor = ordered.groupby('QueryId').Prediction.min()
    continuous = baseline + all_test.QueryId.map(floor).to_numpy() - 1
    continuous[shortlist] = ordered.Prediction.to_numpy()
    return continuous
