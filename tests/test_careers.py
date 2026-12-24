"""Do the parts of a forecast make up the whole of what the rating is worth in it?"""
import numpy as np

import careers
from model import Options


def test_stats_and_court_are_the_rating(H):
    opt = Options(box_fade=.2, edge_fade=.8, age=True, luck_def=1.0, luck_off=.5, start=30000.0, unsure=500.0)
    coef = H.backtest(opt, [2018])[2018]["coef"]
    p, (off, dfn, _) = careers.parts(H, 2018, opt, coef), H.about(2018, opt)[0]
    assert np.allclose(p.off_stats + p.off_court, off[:, 0] * coef[1]) and np.allclose(p.def_stats + p.def_court, dfn[:, 0] * coef[2])
