"""Compares a fresh run of paper_numbers.py with the saved output.

    python3 code/compare_output.py SAVED.json [FRESH.json]

Both files are the parts.json that paper_numbers.py writes.  Every number of the paper has to agree to one unit of its last printed
digit.  Numbers below 1e-6 that measure rounding (their keys begin with check) only have to stay below 1e-6.  Ends with an error if
anything differs, if a number is missing or if one is new.
"""
import json
import os
import re
import sys


def read(text):
    """(value, unit of the last printed digit) of a number as it is printed for LaTeX"""
    m = re.fullmatch(r"(-?\d+(?:\.(\d+))?)(?:\\times 10\^\{(-?\d+)\})?", text)
    if not m:
        return None
    scale = 10.0**int(m[3] or 0)
    return float(m[1]) * scale, 10.0**-len(m[2] or "") * scale


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    files = [sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "output", "parts.json")]
    saved, fresh = ({k: v for part in json.load(open(f)).values() for k, v in part["vals"].items()} for f in files)
    bad = [f"missing or new: {k}" for k in sorted(saved.keys() ^ fresh.keys())]
    for k in sorted(saved.keys() & fresh.keys()):
        a, b = read(saved[k]), read(fresh[k])
        if a is None or b is None:
            ok = saved[k] == fresh[k]
        elif k.startswith("check") and a[0] < 1e-6:
            ok = b[0] < 1e-6
        else:
            ok = abs(a[0] - b[0]) <= 1.001 * max(a[1], b[1])
        if not ok:
            bad.append(f"differs: {k}  saved {saved[k]}  now {fresh[k]}")
    print("\n".join(bad) or f"all {len(saved)} numbers agree with the saved output")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
