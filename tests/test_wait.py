"""Does the morning's run wait for last night's games, and only then? And does it ask for the next morning's once? With stand-ins for gh."""
import os
import subprocess

import pytest

OLD, NEW = "2027-01-09T15:19:00Z", "2027-01-10T15:19:00Z"
POSTED = [NEW] * 3


def wait(tmp_path, clock, answers, most, late="", day="2027-01-10"):
    """What it says and how often it asked, and `output` gets what it tells the workflow. `answers` are what gh says, one after the other, and the last three again and again."""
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
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "NOW": f"{day}T{clock}", "PAUSE": "0", "LATE": late, "GITHUB_OUTPUT": str(tmp_path / "output")}
    r = subprocess.run(["bash", ".github/wait_for_source.sh", str(most)], capture_output=True, text=True, env=env, timeout=30)
    assert r.returncode == 0, r.stderr
    asked = tmp_path / "asked"
    return r.stdout, len(asked.read_text().split()) if asked.exists() else 0


@pytest.mark.parametrize("clock", ["00:13", "07:59", "21:45", "23:57"])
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
    assert wait(tmp_path, "10:00", ["", "", ""], 1, day="2026-10-10") == ("Waiting up to 1 minutes.\nA file is missing, so the season hasn't started.\n", 15)
    (tmp_path / "asked").unlink()
    assert wait(tmp_path, "10:00", [*["", "", ""] * 6, *POSTED], 1) == ("Waiting up to 1 minutes.\nPosted.\n", 21)      # in January it comes back


def test_it_stops_in_time_for_noon_in_new_york(tmp_path):
    assert wait(tmp_path, "15:20", POSTED, 340)[0].startswith("Waiting up to 30 minutes.")
    (tmp_path / "asked").unlink()
    assert wait(tmp_path, "09:47", POSTED, 340)[0].startswith("Waiting up to 340 minutes.")


def told(tmp_path):
    return (tmp_path / "output").read_text() if (tmp_path / "output").exists() else ""


@pytest.mark.parametrize("answers, late, says", [
    ([NEW, NEW, OLD], "", "late=true\n"), ([NEW, NEW, OLD], "false", "late=true\n"),     # by hand it is "false", on the schedule it is empty
    ([NEW, NEW, OLD], "true", ""),                                          # a late run doesn't start another
    (POSTED, "", "")])
def test_it_asks_for_a_late_run(tmp_path, answers, late, says):
    wait(tmp_path, "10:00", answers, 0, late)
    assert told(tmp_path) == says


@pytest.mark.parametrize("answers, day, says", [
    ([NEW, NEW, OLD], "2027-01-10", "late=true\n"), (["", "", ""], "2027-01-10", "late=true\n"), (["", "", ""], "2026-10-10", ""),
    (POSTED, "2027-01-10", "")])
def test_after_noon_it_looks_once(tmp_path, answers, day, says):
    assert wait(tmp_path, "18:07", answers, 340, day=day)[1] == 3
    assert told(tmp_path) == says


def test_a_late_run_looks_in_the_afternoon(tmp_path):
    assert wait(tmp_path, "15:52", [OLD, NEW, NEW, *POSTED], 340, "true") == ("Waiting up to 340 minutes.\nPosted.\n", 6)
    (tmp_path / "asked").unlink()
    assert wait(tmp_path, "21:15", POSTED, 340, "true")[0].startswith("Waiting up to 30 minutes.")
    (tmp_path / "asked").unlink()
    assert wait(tmp_path, "21:45", POSTED, 340, "true") == ("No need to wait at 21:45 UTC.\n", 0)


def ask(tmp_path, now="2026-12-27T15:22", timer="1200", asked="0", errors=0):
    """Its exit code, and what it started. gh fails the first `errors` times."""
    gh = tmp_path / "gh"
    gh.write_text(f"""#!/bin/bash
echo >> {tmp_path}/calls
if (($(wc -l < {tmp_path}/calls) <= {errors})); then exit 1; fi
case "$1 $2" in
  "api repos/a/b/environments") echo {timer};;
  "run list") echo {asked};;
  "workflow run") echo "$3" >> {tmp_path}/started;;
  *) exit 1;;
esac
""")
    gh.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "NOW": now, "PAUSE": "0", "GH_REPO": "a/b"}
    code = subprocess.run(["bash", ".github/ask_for_tomorrow.sh"], capture_output=True, env=env, timeout=30).returncode
    started = tmp_path / "started"
    return code, started.read_text().split() if started.exists() else []


@pytest.mark.parametrize("now", ["2026-10-20T15:22", "2027-01-08T14:10", "2027-04-09T23:39"])
def test_it_asks_for_tomorrow(tmp_path, now):
    assert ask(tmp_path, now) == (0, ["tomorrow.yml"])


@pytest.mark.parametrize("now", ["2027-05-01T15:22", "2027-09-30T15:22",      # no games
                                 "2027-01-08T00:09", "2027-01-08T14:09"])   # the next would come in the night
def test_not_in_summer_or_too_early(tmp_path, now):
    assert ask(tmp_path, now) == (0, [])


def test_it_asks_once(tmp_path):
    assert ask(tmp_path, asked="1") == (0, [])


@pytest.mark.parametrize("timer", ["0", "30"])
def test_never_without_the_timer(tmp_path, timer):                          # or the two workflows would start each other without end
    assert ask(tmp_path, timer=timer) == (1, [])


def test_it_tries_again(tmp_path):
    assert ask(tmp_path, errors=3) == (0, ["tomorrow.yml"])
    for f in ("calls", "started"):
        (tmp_path / f).unlink()
    assert ask(tmp_path, errors=9) == (1, [])
