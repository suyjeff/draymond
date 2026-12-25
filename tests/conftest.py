"""Seasons that several test files need, read once."""
import run

run.one_thread()                                                            # before numpy is imported

import numpy as np
import pytest

from model import History


@pytest.fixture(scope="session")
def H():
    return History(range(2015, 2019))


@pytest.fixture(scope="session")
def before(H):
    """The same history before 2018-19 was played."""
    short = History(range(2015, 2018))
    short.born = H.born[np.searchsorted(H.players, short.players)]       # three birthdates only turn up in the 2018-19 roster
    return short
