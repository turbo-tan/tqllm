"""The converter and quantiser tests need NumPy and gguf in the python3 that ctest runs. CMake runs this when it configures
the tests (a notice), and ctest runs it before those tests (fixture python_modules): without the modules they are reported
as not run, with this one message, and never pass or skip unnoticed."""
import importlib.util
import sys

NEEDED = ("numpy", "gguf")


def missing(names=NEEDED, find=importlib.util.find_spec):
    return [n for n in names if find(n) is None]


def message(names, python):
    return (f"{python} has no {' and no '.join(names)}: the converter and quantiser tests cannot run. "
            f"Install with: {python} -m pip install {' '.join(names)} (or put another python3 first on PATH). "
            "tqserve and the other programs do not need them.")


if __name__ == "__main__":
    gone = missing()
    if gone:
        print(message(gone, sys.executable))
        sys.exit(1)
    print("python modules: ok")
