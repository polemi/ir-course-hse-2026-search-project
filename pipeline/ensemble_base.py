from jina_wide import EXPERIMENT, previous_model
from nemotron_rank import mix_top
from ranking_features import align, design


def anchors(block, training, training_lexical, checked_lexical, target_part):
    features = {variant: design(block, target_part, checked_lexical, variant) for variant in (False, 'adapted')}
    base = previous_model(training, features, training_lexical, block)
    neural = align(block[3], EXPERIMENT / f'{target_part}_nemotron.csv', block[-1])
    return mix_top(block, base, neural, .40)
