from rank_fusion import rerank as rerank_wide
from gain_context import matrices
from gain_lgbm import learn
from gain_ndcg import model_gains
from gain_rank import reorder


def design_for(part, block, lexical, hosts, priors):
    normal = matrices(part, block, lexical, hosts, priors)
    wide = matrices(part, block, lexical, hosts, priors, width=24)
    return {20: (normal[0], normal[1]['sites']), 24: (wide[0], wide[1]['sites'])}


def predictions(block, initial, fitting, fitting_pairs, checked):
    fitting_rows, fitting_matrix = fitting[20]
    checked_rows, checked_matrix = checked[20]
    cat = model_gains(fitting_rows, fitting_matrix, fitting_pairs, checked_rows, checked_matrix, ('plain',))['plain']
    light = learn(fitting_rows, fitting_matrix, checked_rows, checked_matrix, ('probability',))['probability']
    wide_rows, wide_matrix = fitting[24]
    wide_check_rows, wide_check_matrix = checked[24]
    wide = model_gains(wide_rows, wide_matrix, fitting_pairs, wide_check_rows, wide_check_matrix, ('plain',))['plain']
    lgb_rank = reorder(block, initial, .5 * (light + cat), .35)
    wide_rank = rerank_wide(block, initial, wide, 24, 24, .35)
    # Шкалы разные, поэтому смешиваем позиции
    return .5 / (8 - lgb_rank) + .5 / (8 - wide_rank)
