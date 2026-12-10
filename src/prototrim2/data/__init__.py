"""Dataset adapters for ProtoTRIM2.

Every dataset is reduced to the same unit: a list of ``GraphCandidate``
examples plus the shapes and ground truth the runner needs.  Graph tasks
contribute whole graphs; node tasks contribute target-centred ego graphs.

Dataset-specific semantics live here, never in model code.
"""

from __future__ import annotations

from ..config import SYNTHETIC_DATASET_NAMES, DatasetConfig, ProtoTRIM2Config
from .benchmarks import LOADERS as _BENCHMARK_LOADERS
from .bundle import DatasetBundle, validate_dataset_bundle
from .custom import LOADERS as _CUSTOM_LOADERS
from .spatial import LOADERS as _SPATIAL_LOADERS

_LOADERS = {**_BENCHMARK_LOADERS, **_SPATIAL_LOADERS, **_CUSTOM_LOADERS}


def load_dataset(config: ProtoTRIM2Config | DatasetConfig) -> DatasetBundle:
    """Resolve a dataset config into a :class:`DatasetBundle`."""
    dataset = config.dataset if isinstance(config, ProtoTRIM2Config) else config
    if dataset.name in SYNTHETIC_DATASET_NAMES:
        raise ValueError(
            f"dataset {dataset.name!r} is an in-process mathematical smoke "
            "fixture and has no loader; it must not produce scientific results"
        )
    loader = _LOADERS.get(dataset.name)
    if loader is None:
        raise ValueError(f"no dataset loader for {dataset.name!r}")
    bundle = loader(dataset)
    validate_dataset_bundle(bundle, context=f"dataset {bundle.name!r}")
    if isinstance(config, ProtoTRIM2Config) and bundle.task != config.model.task:
        raise ValueError(
            f"dataset {bundle.name!r} produced task {bundle.task!r} but the "
            f"config declares {config.model.task!r}"
        )
    return bundle



__all__ = ["DatasetBundle", "load_dataset", "validate_dataset_bundle"]
