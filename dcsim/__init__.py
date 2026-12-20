"""dcsim: synthetic liquid-cooled data-center thermal data generator (S&DS 3650 final project).

Quick start::

    import dcsim
    ds = dcsim.generate(preset="base")            # in-memory dataset
    ds.save("data/base")                          # npz + csv + config.yaml
    data, arrays = dcsim.load_dataset("base")     # PyG Data + numpy arrays
"""
__version__ = "0.1.0"

from .config import EXPOSED_PARAMS, LAYOUTS, PRESETS, SimConfig, preset_config  # noqa: E402
from .dataset import Dataset, load_saved, save_dataset  # noqa: E402
from .generator import generate  # noqa: E402
from .loader import LoadedDataset, default_data_dir, load_dataset  # noqa: E402

__all__ = [
    "generate", "save_dataset", "load_saved", "load_dataset", "LoadedDataset", "default_data_dir",
    "Dataset", "SimConfig", "PRESETS", "LAYOUTS", "EXPOSED_PARAMS", "preset_config", "__version__",
]
