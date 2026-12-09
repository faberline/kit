"""Print uncovered lines per file from `llvm-cov export` JSON, with LLVM's
LineCoverageStats rules (the rules behind the summary line counts)."""
import json, sys
d = json.load(open(sys.argv[1]))["data"][0]
total = 0
for f in d["files"]:
    segs = f["segments"]  # [line, col, count, has_count, is_region_entry, is_gap]
    if not segs:
        continue
    by_line = {}
    for s in segs:
        by_line.setdefault(s[0], []).append(s)
    wrapped = None
    missing = []
    last = segs[-1][0]
    for line in range(1, last + 1):
        ls = by_line.get(line, [])
        start = lambda s: (not s[5]) and s[3] and s[4]
        mrc = 0
        for s in ls:
            if mrc >= 2: break
            if start(s): mrc += 1
        skipped = bool(ls) and (not ls[0][3]) and ls[0][4]
        mapped = (not skipped) and ((wrapped is not None and wrapped[3]) or mrc > 0)
        if mapped:
            cnt = wrapped[2] if wrapped is not None else 0
            if mrc:
                for s in ls:
                    if start(s): cnt = max(cnt, s[2])
            if cnt == 0:
                missing.append(line)
        if ls:
            wrapped = ls[-1]
    ln = f["summary"]["lines"]
    unc = ln["count"] - ln["covered"]
    total += unc
    if unc or missing:
        name = f["filename"].split("/crates/", 1)[-1]
        print(f"crates/{name}: summary {unc}, computed {len(missing)}: {missing}")
print("total summary uncovered", total)
