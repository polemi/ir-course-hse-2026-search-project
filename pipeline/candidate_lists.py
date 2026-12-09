import pandas as pd
from ensemble_base import anchors
from gain_context import load_priors
from gain_mix import design_for, predictions
from jina_wide import EXPERIMENT, PARTS
from first_stages import RUN
from ranking_features import HERE, align, read_blocks, read_features, top_indices
from solution import save_csv


def prepare(parts):
    pending = [part for part in parts if not (EXPERIMENT / f'{part}_margin_anchor.csv').exists()]
    if not pending:
        return
    train, test = read_features()
    hosts = pd.read_csv(HERE / 'train_document_hosts.csv.gz', keep_default_na=False)
    priors = load_priors()
    blocks = {part: read_blocks(part) for part in PARTS}
    source = {part: design_for(part, block, train, hosts, priors) for part, block in blocks.items()}
    for part in pending:
        if part == 'test':
            block = read_blocks('test')
            test_hosts = pd.read_csv(RUN / 'test_hosts.csv', keep_default_na=False)
            target = design_for('test', block, test, test_hosts, priors)
            fitting = list(blocks.items())
            learned = {width: tuple(pd.concat([source[name][width][index] for name in PARTS], ignore_index=True)
                                    for index in (0, 1)) for width in (20, 24)}
            labeled = pd.concat([blocks[name][0] for name in PARTS], ignore_index=True)
            initial = anchors(block, fitting, train, test, part)
        else:
            block = blocks[part]
            other = next(name for name in PARTS if name != part)
            target, learned = source[part], source[other]
            labeled = blocks[other][0]
            initial = anchors(block, [(other, blocks[other])], train, train, part)
        ranks = predictions(block, initial, learned, labeled, target)
        save_csv(block[0][block[-1]].assign(Prediction=ranks), EXPERIMENT / f'{part}_margin_anchor.csv')
        print(f'{part}: cached baseline for {block[0].QueryId.nunique():,} queries', flush=True)


def data(part):
    block = read_blocks(part)
    pairs, keys = block[0], block[-1]
    scores = align(pairs, EXPERIMENT / f'{part}_margin_anchor.csv', keys)
    return pairs, keys, scores


def ranking_pairs(pairs):
    return pairs.drop(columns='ObjectId', errors='ignore')


def select_texts(pairs, scores, width, passages, keys):
    indices = top_indices(ranking_pairs(pairs), scores, width)
    chosen = pairs.iloc[indices][keys]
    texts = chosen.merge(passages[keys + ['Query', 'Passage']], on=keys, how='left', validate='one_to_one')
    if texts[['Query', 'Passage']].isna().any().any():
        raise ValueError('Missing candidate text')
    return texts
