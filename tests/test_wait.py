"""Does the morning's run wait for last night's games, and only then? With a stand-in for gh that says when each file was posted."""
import os
import subprocess

import pytest

OLD, NEW = "2027-01-09T15:19:00Z", "2027-01-10T15:19:00Z"
POSTED = [NEW] * 3


def wait(tmp_path, clock, answers, most):
    """What it says and how often it asked. `answers` are what gh says, one after the other, and the last three again and again."""
    looks = [answers[i:i + 3] for i in range(0, len(answers), 3)]
    for i, a in enumerate(a for look in looks for a in look):
        (tmp_path / str(i)).write_text(a)
    gh = tmp_path / "gh"
    gh.write_text(f"""#!/bin/bash
cd {tmp_path}
echo asked >> asked
n=$(($(wc -l < asked) - 1))
if ((n >= {len(answers)})); then n=$((n % 3 + {len(answers) - 3})); fi
a=$(cat $n)
if [ "$a" = down ]; then exit 1; fi
echo "$a"
""")
    gh.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "NOW": f"2027-01-10T{clock}", "PAUSE": "0"}
    r = subprocess.run(["bash", ".github/wait_for_source.sh", str(most)], capture_output=True, text=True, env=env, timeout=30)
    assert r.returncode == 0, r.stderr
    asked = tmp_path / "asked"
    return r.stdout, len(asked.read_text().split()) if asked.exists() else 0


@pytest.mark.parametrize("clock", ["00:13", "07:59", "15:50", "23:57"])
def test_other_hours_go_straight_on(tmp_path, clock):
    assert wait(tmp_path, clock, POSTED, 1) == (f"No need to wait at {clock} UTC.\n", 0)


@pytest.mark.parametrize("answers, asked", [
    (POSTED, 3),
    ([OLD, OLD, OLD, NEW, OLD, OLD, NEW, NEW, OLD, *POSTED], 12),             # one after the other
    ([NEW, "down", NEW, *POSTED], 6),                                       # an error is no reason to stop
    ([NEW, "", OLD, *POSTED], 6)])                                          # nor is a file that is just being replaced
def test_the_morning_waits_for_every_file(tmp_path, answers, asked):
    out, n = wait(tmp_path, "08:00", answers, 1)
    assert out.endswith("Posted.\n") and n == asked


def test_it_gives_up(tmp_path):
    assert wait(tmp_path, "10:00", [NEW, NEW, OLD], 0) == ("Waiting up to 0 minutes.\nStill nothing new.\n", 3)
    (tmp_path / "asked").unlink()
    assert wait(tmp_path, "10:00", ["", "", ""], 1) == ("Waiting up to 1 minutes.\nA file is missing, so the season hasn't started.\n", 15)


def test_it_stops_in_time_for_noon_in_new_york(tmp_path):
    assert wait(tmp_path, "15:20", POSTED, 340)[0].startswith("Waiting up to 30 minutes.")
    (tmp_path / "asked").unlink()
    assert wait(tmp_path, "09:47", POSTED, 340)[0].startswith("Waiting up to 340 minutes.")
