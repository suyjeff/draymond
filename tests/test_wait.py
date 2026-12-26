"""Does the morning's run wait for last night's games, and only then? With a stand-in for gh that says when each file was posted."""
import os
import subprocess
from datetime import datetime, timezone

import pytest

TODAY = f"{datetime.now(timezone.utc):%Y-%m-%d}"
OLD, NEW = "2020-01-01T15:19:00Z", f"{TODAY}T15:19:00Z"


def wait(tmp_path, hour, answers):
    """Runs it with no patience. `answers` are what gh says, one after the other."""
    (tmp_path / "answers").write_text("".join(f"{a}\n" for a in answers))
    gh = tmp_path / "gh"
    gh.write_text(f"#!/bin/bash\necho asked >> {tmp_path}/asked\na=$(head -n 1 {tmp_path}/answers); sed 1d {tmp_path}/answers > {tmp_path}/rest; mv {tmp_path}/rest {tmp_path}/answers\n[ \"$a\" = down ] && exit 1\necho \"$a\"\n")
    gh.chmod(0o755)
    r = subprocess.run(["bash", ".github/wait_for_source.sh", "0" if len(answers) <= 2 else "1"], capture_output=True, text=True, env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "HOUR": hour, "PAUSE": "0"})
    asked = tmp_path / "asked"
    return r.returncode, r.stdout, len(asked.read_text().split()) if asked.exists() else 0


@pytest.mark.parametrize("hour", ["00", "07", "16", "23"])
def test_other_hours_go_straight_on(tmp_path, hour):
    assert wait(tmp_path, hour, [])[::2] == (0, 0)


@pytest.mark.parametrize("hour, answers, said", [
    ("08", [NEW, NEW], "Posted"),
    ("10", [OLD, OLD], "Still nothing new"),
    ("10", [NEW, OLD], "Still nothing new"),                                # only part of it is there
    ("10", ["", ""], "hasn't started"),
    ("15", [OLD, OLD, "down", NEW, NEW, OLD, NEW, NEW], "Posted")])           # an error is no reason to stop
def test_the_morning_waits_for_both_files(tmp_path, hour, answers, said):
    code, out, asked = wait(tmp_path, hour, answers)
    assert code == 0 and said in out
    if len(answers) > 2:
        assert asked == len(answers)
