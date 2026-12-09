"""List the public item paths that a crate root reaches, from rustdoc JSON.

Output: one line for each path: kind, path, and the comma-separated features
that gate it. Usage: python3 items.py <crate>.json
"""
import json, sys
d = json.load(open(sys.argv[1]))
idx = d["index"]
KINDS = {"struct","enum","trait","function","constant","static","type_alias","macro","proc_macro","union","trait_alias"}
out = set()
seen = set()
def kind(it):
    return next(iter(it["inner"])) if isinstance(it["inner"], dict) else it["inner"]
import re
def feats(it):
    f = set()
    for a in it.get("attrs") or []:
        t = a.get("other", "") if isinstance(a, dict) else str(a)
        if "CfgTrace" in t:
            f |= set(re.findall(r'name: "feature", value: Some\("([^"]+)"\)', t))
    return f
def walk(mid, path, fs=frozenset()):
    if len(path) > 12: return
    it = idx.get(str(mid))
    if it is None: return
    for cid in it["inner"]["module"]["items"]:
        c = idx.get(str(cid))
        if c is None or c.get("visibility") != "public": continue
        k = kind(c)
        cf = fs | feats(c)
        if k == "module":
            walk(cid, path + [c["name"]], cf)
        elif k == "use":
            u = c["inner"]["use"]
            tid = u.get("id")
            t = idx.get(str(tid)) if tid is not None else None
            name = u["name"]
            if t is None:
                out.add(("reexport-external", "::".join(path + [name]), frozenset(cf))); continue
            tk = kind(t)
            if tk == "module":
                if u.get("is_glob"):
                    walk(tid, path, cf | feats(t))
                else:
                    walk(tid, path + [name], cf | feats(t))
            elif u.get("is_glob") and tk == "enum":
                pass
            else:
                out.add((tk, "::".join(path + [name]), frozenset(cf | feats(t))))
        elif k in KINDS:
            out.add((k, "::".join(path + [c["name"]]), frozenset(cf)))
walk(d["root"], [idx[str(d["root"])]["name"]])
for k, p, f in sorted(out, key=lambda x: (x[1], x[0])):
    print(k, p, ",".join(sorted(f)))
