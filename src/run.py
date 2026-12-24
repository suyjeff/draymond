"""Run a script and leave as soon as it is done. Usage: python src/run.py src/publish.py results/latest.json
                                                  python src/run.py -m pytest -q tests/test_publish.py

pyarrow, which reads our data files, now and then crashes while Python closes, after the script has done its work. The run then shows
as failed. This writes out what is left to print and stops there, without the closing steps, and passes on the script's own exit code.
"""
import os
import runpy
import sys
import traceback
from pathlib import Path


def code(why):
    """The exit code of a SystemExit, as Python would have it: a message is printed and counts as 1."""
    if why is None or isinstance(why, int):
        return int(why or 0) & 0xFF
    print(why, file=sys.stderr)
    return 1


def main(args):
    try:
        if args[0] == "-m":
            sys.argv, sys.path[0] = args[1:], os.getcwd()
            runpy.run_module(args[1], run_name="__main__", alter_sys=True)
        else:
            sys.argv, sys.path[0] = args, str(Path(args[0]).resolve().parent)
            runpy.run_path(args[0], run_name="__main__")
    except SystemExit as end:
        return code(end.code)
    except BaseException:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1:] == ["-m"]:
        raise SystemExit(__doc__)
    done = main(sys.argv[1:])
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except OSError:
        done = done or 1
    os._exit(done)
