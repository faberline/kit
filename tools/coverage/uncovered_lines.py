"""List each uncovered line as the coverage job counts it, and check the list
in docs/coverage.md (#560).

Usage: uncovered_lines.py SUMMARY_JSON LLVM_COV_TARGET [DOC]

SUMMARY_JSON is the output of `cargo llvm-cov --json --summary-only`.
LLVM_COV_TARGET is the directory with the profile data and the instrumented
binaries (`target/llvm-cov-target`).
DOC, if given, is docs/coverage.md. The script then fails when an uncovered
line is not in its table, when a row of the table matches no uncovered line,
or when its "Count:" line is not the number of uncovered lines.

How the lines are counted: the shared coverage action (stable.py) counts each
function from the test binary that covers most of its lines. This script reads
each binary alone, gets the lines of each function with the line rules of
llvm-cov, and takes the uncovered lines of that best copy. The sum must be the
uncovered count of the merged summary; if it is not, the script fails, so it
never checks against a different count. The comparison is per file. A file
with no uncovered line in the summary is left out: there stable.py kept the
larger value of cargo llvm-cov.

A table row is `| file | code | reason | why |`. `file` is the path below
`crates/`, `code` is the text of the line, without the indentation, in
backticks. A `|` in the code is written `\\|`. A row matches each uncovered
line of that file with that text.
"""

import json
import os
import re
import subprocess
import sys

SKIP_DIRS = {"incremental", ".fingerprint", "fingerprint", "build"}
OBJECT_SUFFIXES = {"", ".so", ".dylib"}

# Region kinds of the llvm-cov JSON export.
CODE, EXPANSION, SKIPPED, GAP = 0, 1, 2, 3


def fail(message):
    print(f"::error::uncovered_lines.py: {message}")
    sys.exit(1)


def llvm_cov():
    tool = os.environ.get("LLVM_COV")
    if tool:
        return tool
    sysroot = subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip()
    verbose = subprocess.check_output(["rustc", "-vV"], text=True)
    host = next(line[6:] for line in verbose.splitlines() if line.startswith("host: "))
    return os.path.join(sysroot, "lib", "rustlib", host, "bin", "llvm-cov")


def profile_data(target):
    found = sorted(name for name in os.listdir(target) if name.endswith(".profdata"))
    if len(found) != 1:
        fail(f"{target} has {len(found)} .profdata files; 1 is necessary")
    return os.path.join(target, found[0])


def object_files(target):
    found = []
    for directory, subdirs, names in os.walk(target):
        subdirs[:] = sorted(d for d in subdirs if d not in SKIP_DIRS)
        for name in names:
            path = os.path.join(directory, name)
            if os.path.splitext(name)[1] not in OBJECT_SUFFIXES:
                continue
            if os.path.islink(path) or not os.access(path, os.X_OK):
                continue
            found.append(path)
    return sorted(found)


def function_lines(regions):
    """line -> execution count, for the mapped lines of one function.

    The rules of llvm-cov (LineCoverageStats): a line is mapped when the
    region that wraps it from the line before has a count, or when a counted
    region starts on it, and it does not start with a skipped region. Its
    count is the largest of the wrapping count and the counts of the regions
    that start on it.
    """
    regions = [r for r in regions if r[5] == 0 and r[7] in (CODE, EXPANSION, SKIPPED, GAP)]
    if not regions:
        return {}
    # Sort by start; for the same start the larger region first (outer).
    regions.sort(key=lambda r: (r[0], r[1], -r[2], -r[3]))
    first = regions[0][0]
    last = max(r[2] for r in regions)
    lines = {}
    for line in range(first, last + 1):
        wrapped = None
        for r in regions:
            if r[0] >= line:
                break
            if r[2] >= line:
                wrapped = r  # the latest start that is still open: innermost
        on_line = [r for r in regions if r[0] == line]
        skipped = bool(on_line) and on_line[0][7] == SKIPPED
        starts = [r for r in on_line if r[7] in (CODE, EXPANSION)]
        wrapped_count = wrapped is not None and wrapped[7] != SKIPPED
        if skipped or not (wrapped_count or starts):
            continue
        count = wrapped[4] if wrapped_count else 0
        for r in starts:
            count = max(count, r[4])
        lines[line] = count
    return lines


def best_copies(target, wanted):
    """(file, function start) -> the missed lines of its best copy."""
    tool = llvm_cov()
    profdata = profile_data(target)
    best = {}
    for obj in object_files(target):
        out = subprocess.run(
            [tool, "export", f"-instr-profile={profdata}", obj],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        if out.returncode != 0 or not out.stdout:
            continue
        for export in json.loads(out.stdout)["data"]:
            for function in export.get("functions", []):
                filenames = function.get("filenames") or []
                if not filenames or filenames[0] not in wanted:
                    continue
                first = next((r for r in function["regions"] if r[5] == 0), None)
                if first is None:
                    continue
                lines = function_lines(function["regions"])
                missed = sorted(line for line, count in lines.items() if count == 0)
                covered = len(lines) - len(missed)
                key = (filenames[0], (first[0], first[1]))
                old = best.get(key)
                if old is None or covered > old[0] or (covered == old[0] and len(missed) < len(old[1])):
                    best[key] = (covered, missed)
    return best


def uncovered(summary_path, target):
    with open(summary_path, encoding="utf-8") as f:
        data = json.load(f)["data"][0]
    per_file = {
        entry["filename"]: entry["summary"]["lines"]["count"] - entry["summary"]["lines"]["covered"]
        for entry in data["files"]
    }
    lines_of = {}
    for (path, _), (_, missed) in sorted(best_copies(target, set(per_file)).items()):
        lines_of.setdefault(path, []).extend(missed)
    found = []
    errors = []
    for path, expected in sorted(per_file.items()):
        missed = sorted(set(lines_of.get(path, [])))
        name = path.split("/crates/", 1)[-1]
        if expected == 0:
            # stable.py keeps the value of cargo llvm-cov when it is larger.
            continue
        if len(missed) != expected:
            errors.append(f"crates/{name}: found {len(missed)} uncovered lines {missed}, the summary has {expected}")
            continue
        with open(path, encoding="utf-8") as f:
            source = f.read().splitlines()
        for line in missed:
            found.append((name, line, source[line - 1].strip()))
    if errors:
        fail("; ".join(errors))
    return found


def unescape(cell):
    cell = cell.strip()
    if cell.startswith("`") and cell.endswith("`"):
        cell = cell[1:-1]
    return cell.replace("\\|", "|").strip()


def doc_rows(doc_path):
    rows = []
    count = None
    with open(doc_path, encoding="utf-8") as f:
        for number, text in enumerate(f, 1):
            match = re.match(r"Count: (\d+) lines", text)
            if match:
                count = int(match.group(1))
            if not text.startswith("| `"):
                continue
            cells = re.split(r"(?<!\\)\|", text.strip())[1:-1]
            if len(cells) != 4:
                fail(f"{doc_path}:{number}: a row needs 4 cells")
            rows.append((unescape(cells[0]), unescape(cells[1]), number))
    return rows, count


def main(argv):
    if len(argv) not in (3, 4):
        print(__doc__.strip(), file=sys.stderr)
        return 2
    found = uncovered(argv[1], argv[2])
    for name, line, text in found:
        print(f"{name}:{line}: {text}")
    print(f"{len(found)} uncovered lines")
    if len(argv) == 3:
        return 0
    rows, count = doc_rows(argv[3])
    errors = []
    listed = {(file, code) for file, code, _ in rows}
    for name, line, text in found:
        if (name, text) not in listed:
            errors.append(f"crates/{name}:{line} is not covered and not in {argv[3]}: {text}")
    seen = {(name, text) for name, _, text in found}
    for file, code, number in rows:
        if (file, code) not in seen:
            errors.append(f"{argv[3]}:{number}: no uncovered line matches this row: {file} {code}")
    if count != len(found):
        errors.append(f"{argv[3]}: the Count line says {count}, the job finds {len(found)}")
    for error in errors:
        print(f"::error::{error}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
