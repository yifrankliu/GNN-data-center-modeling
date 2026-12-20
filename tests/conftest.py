import warnings

import pytest

import dcsim

warnings.filterwarnings("ignore", message="The given NumPy array is not writable")


@pytest.fixture(scope="session")
def base():
    """Full 14-day base dataset (also used for the runtime test)."""
    return dcsim.generate(preset="base")


@pytest.fixture(scope="session")
def small():
    """Two-day base dataset for quick structural tests."""
    return dcsim.generate(preset="base", days=2)


@pytest.fixture(scope="session")
def high():
    """Strong coupling: guarantees some throttling."""
    return dcsim.generate(preset="coupling_high")
