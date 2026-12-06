from elasticai.explorer import HWNASParameters
from elasticai.explorer.hw_nas.search_space.exhaustive_sampler import ExhaustiveGridSampler


def search_one(explorer, *, save_checkpoints=False):
    (result,) = explorer.search(
        ExhaustiveGridSampler(shuffle=False),
        hw_nas_parameters=HWNASParameters(
            max_search_trials=1, top_n_models=1, save_checkpoints=save_checkpoints
        ),
        count_search_space=False,
    )
    return result
