import pandas as pd
from domains import add_priors
from gain_rank import build
from jina_wide import WIDTH
from first_stages import RUN


NEURAL = ['bge', 'adapted', 'jina1', 'jina2', 'jina20', 'nemotron', 'gte']


def load_priors():
    priors = {}
    for level in ('Domain', 'Host'):
        names = [f'{level}_support', f'{level}_good_residual_12', f'{level}_strong_residual_12']
        table = pd.read_csv(RUN / f'domain_prior_{level}.csv', usecols=[level, *names],
                            keep_default_na=False, float_precision='round_trip')
        priors[level] = table.set_index(level)
    return priors


def matrices(part, block, lexical, hosts, priors, width=WIDTH):
    rows, core = build(part, block, lexical, True, True, width=width)
    model_ranks = core[[name + '_rank' for name in NEURAL]]
    group = rows.QueryId.to_numpy()
    votes = pd.DataFrame(dict(
        rank_mean=model_ranks.mean(axis=1),
        rank_std=model_ranks.std(axis=1),
        top_votes=model_ranks.ge(.83).sum(axis=1),
        jina_disagree=(core.jina1_rank - core.jina2_rank).abs(),
        nemotron_jina_disagree=(core.nemotron_rank - core.jina20_rank).abs(),
        bge_jina_disagree=(core.bge_rank - core.jina20_rank).abs(),
    ))
    distribution = core[NEURAL + ['anchor']].groupby(group, sort=False)
    confidence = pd.concat([distribution.transform('std').add_suffix('_within_query_sd'),
                            distribution.transform('max').add_suffix('_within_query_max')], axis=1)
    sites = add_priors(rows, pd.DataFrame(index=core.index), hosts, priors)
    by_domain = rows[['DocumentId', 'QueryId']].merge(hosts[['DocumentId', 'Domain']], on='DocumentId',
                                                      how='left', validate='many_to_one', sort=False)
    sites['domain_candidates'] = by_domain.groupby(['QueryId', 'Domain'], dropna=False).Domain.transform('size')
    context = pd.concat([votes, confidence], axis=1)
    return rows, {'baseline': core, 'sites': pd.concat([core, sites], axis=1),
                  'agreement': pd.concat([core, context], axis=1),
                  'combined': pd.concat([core, sites, context], axis=1)}
