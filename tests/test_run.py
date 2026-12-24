"""Does run.py pass on what a script prints and how it ends?"""
import subprocess
import sys

import pytest


def run(*args, cwd="."):
    r = subprocess.run([sys.executable, "src/run.py", *map(str, args)], capture_output=True, text=True, cwd=cwd)
    return r.returncode, r.stdout, r.stderr


@pytest.mark.parametrize("last, code, said", [("", 0, ""), ("raise SystemExit", 0, ""), ("raise SystemExit(3)", 3, ""), ("raise SystemExit('Not published')", 1, "Not published"), ("1 / 0", 1, "ZeroDivisionError")])
def test_a_script_ends_as_it_would_have(tmp_path, last, code, said):
    (tmp_path / "beside.py").write_text("x = 5")
    (tmp_path / "a.py").write_text(f"import sys, beside\nif __name__ == '__main__':\n    print(sys.argv[1:], beside.x)\n    {last or 'pass'}\n")
    got, out, err = run(tmp_path / "a.py", "b", "--c")
    assert (got, out) == (code, "['b', '--c'] 5\n") and said in err


def test_a_failing_test_still_fails(tmp_path):
    (tmp_path / "test_a.py").write_text("def test_a():\n    assert False\n")
    assert run("-m", "pytest", "-q", tmp_path / "test_a.py")[0] == 1
    (tmp_path / "test_a.py").write_text("def test_a():\n    pass\n")
    assert run("-m", "pytest", "-q", tmp_path / "test_a.py")[0] == 0
