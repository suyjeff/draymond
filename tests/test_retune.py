"""The shortcut used for retuning has to give the real forecast's miss."""
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import settings
from model import History, Options


@pytest.mark.skipif(not (ROOT / "data" / "built" / "2016" / "plays.parquet").exists(), reason="needs the seasons built")
def test_quick_sums_match_the_real_forecast(monkeypatch):
    import retune
    monkeypatch.setattr(settings, "RETUNE", dict(pull_off=(8000, 16000), pull_def=(2000,), pad=(300, 1000), box_fade=(.5,), edge_fade=(1,)))
    base = Options(.2, .8, True, 1, .5, 32000., start=3e4, unsure=500)
    H = History(range(2012, 2017))
    quick = retune.Quick(H, base)
    for asof in range(2012, 2016):
        quick.prepare(asof)
    for change in (dict(pull_off=16000, pad=300), dict(pull_off=8000, pad=1000)):
        o = replace(base, pull_def=2000, box_fade=.5, edge_fade=1, **change)
        real, fast = H.backtest(o, [2015, 2016]), quick.errors(o, 2016)
        assert all(abs(real[T]["error"] - fast[T]) < 1e-3 for T in real)


def test_the_defaults_are_the_settings_in_use():
    assert (Options().pull_off, Options().pull_def, Options().pad) == (*settings.BLEND, settings.BOX_PAD)
