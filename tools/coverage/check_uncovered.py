"""Fail when the uncovered line count is not the recorded value (#636).

Usage: check_uncovered.py SUMMARY_JSON RECORD [BASE_RECORD]

SUMMARY_JSON is the coverage summary of the shared coverage action
(`$RUNNER_TEMP/coverage-summary.json`): the line coverage of all test binaries,
merged. It has the format of `cargo llvm-cov --json --summary-only`.
RECORD holds one number: the uncovered line count of the workspace.
BASE_RECORD, if given, is RECORD on the base branch.

The check has no tolerance:
- More uncovered lines than RECORD fails. A change must not lose coverage.
- Fewer uncovered lines than RECORD also fails, with the value to write.
  RECORD thus stays exact, and a later loss cannot hide in the gap.
- A RECORD larger than BASE_RECORD fails. The record only goes down.
"""

import json
import sys


def read_record(path):
    with open(path, encoding="utf-8") as f:
        return int(f.read().strip())


def main(argv):
    if len(argv) not in (3, 4):
        print(__doc__.strip(), file=sys.stderr)
        return 2
    with open(argv[1], encoding="utf-8") as f:
        lines = json.load(f)["data"][0]["totals"]["lines"]
    uncovered = lines["count"] - lines["covered"]
    record = read_record(argv[2])
    print(f"uncovered lines: {uncovered} of {lines['count']}, record: {record}")
    errors = []
    if len(argv) == 4:
        base = read_record(argv[3])
        if record > base:
            errors.append(f"the record went up from {base} to {record}; it only goes down")
    if uncovered > record:
        errors.append(f"{uncovered - record} more uncovered lines than the record; add tests")
    elif uncovered < record:
        errors.append(f"coverage went up: write {uncovered} to {argv[2]}")
    for error in errors:
        print(f"::error::{error}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
