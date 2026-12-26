"""Select the local CUDA pair before importing any model or inference engine."""
from . import runtime


def start(idx,experiment,urls,gate,devices,argument):
    pair=runtime.PAIRS[idx//2]
    runtime.select_pair(pair)
    if experiment=="head":
        from .head_probe import worker
    elif experiment=="host":
        from .host_load import worker
    elif experiment=="shrink":
        from .shrink_trial import worker
    else:
        raise ValueError(experiment)
    worker(idx,urls,argument,gate,devices)
