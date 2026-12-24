import numpy as np
import pandas as pd

import ruled_out


def test_which_reasons_end_a_season():
    yes = ["Injury/Illness - Left Knee; Torn ACL", "Injury/Illness - Right Acl; Tear", "Right ACL Repair /", "Left Knee; Anterior Cruciate Ligament Tear", "Right Achilles; Rupture", "Left Achilles' tendon tear -", "Left Achilles surgery -", "Left Torn ACL/ MCL", "Left Ankle; Torn Achilles", "Ruptured Left Achilles", "Right Knee; Torn ACL, MCL Sprain", "Left Ankle; Sprain; Right Knee; Torn ACL"]
    no = ["Left ACL; Sprain", "Left Knee; Sprain/ACL", "Injury Management - ACL Recovery", "Right Achilles; Soreness", "Left Achilles; Tendinopathy", "Left Knee; Surgery", "Oracle; Tear", "", "Left Achilles; Soreness; Right Knee; Surgery", "Sprain; Anterior Cruciate Ligament"]
    assert ruled_out.over(yes).all() and not ruled_out.over(no).any()


def test_only_after_he_has_played_and_until_he_plays_again():
    day = pd.Timestamp
    listed = pd.DataFrame([(1, "out", "ACL; Tear", "2024-12-01"), (1, "out", "ACL; Tear", "2024-12-05"), (2, "out", "ACL; Tear", "2024-12-01"), (3, "questionable", "ACL; Tear", "2024-12-01"), (4, "out", "ACL; Tear", "2024-12-01")], columns=["player", "group", "whole", "day"]).assign(day=lambda t: pd.to_datetime(t.day))
    played = pd.DataFrame([(1, "2024-11-01"), (3, "2024-11-01"), (4, "2024-11-01"), (4, "2024-12-20"), (2, "2025-01-10")], columns=["player", "day"]).assign(day=lambda t: pd.to_datetime(t.day))
    since = ruled_out.ruled(listed, played)
    assert since.values.tolist() == [[1, day("2024-12-01")], [1, day("2024-12-05")], [4, day("2024-12-01")]]
    assert ruled_out.gone(since, played, day("2024-11-30")) == set()
    assert ruled_out.gone(since, played, day("2024-12-15")) == {1, 4}
    assert ruled_out.gone(since, played, day("2024-12-25")) == {1}          # what he does later isn't used before


def test_someone_who_came_back_can_be_ruled_out_again():
    played = pd.DataFrame({"player": 1, "day": pd.to_datetime(["2024-11-01", "2024-12-01", "2025-01-03"])})
    t = pd.DataFrame({"player": 1, "day": pd.to_datetime(["2024-11-10", "2025-01-05"])})
    assert ruled_out.gone(t, played, pd.Timestamp("2025-01-04")) == set() and ruled_out.gone(t, played, pd.Timestamp("2025-01-13")) == {1}


def test_gains_are_zero_when_nothing_changes():
    t = pd.DataFrame({"season": np.repeat([1, 2], 4), "wins": 5., "went": [True, False] * 4, "now": 6., "ruled": 6., "has ruled": [True, False] * 4, "regular ruled": False, "playoffs now": .5, "playoffs ruled": .5})
    g = ruled_out.gains(t, "ruled")
    assert g.wins == (0, 0) and g.playoffs == (0, 0) and g.n == 4
