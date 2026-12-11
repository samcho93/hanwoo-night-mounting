"""Copy the frames of every segment Claude judged as mounting into one flat folder.
Sources: pilot verdicts (claude_pilot.csv, 110 segments) + per-batch verdicts written by Claude after viewing the sheets (all_sheets/batch_*/verdicts.txt)."""
import csv, glob, json, os, shutil, sys
from pathlib import Path
import pandas as pd

S = Path(sys.argv[1] if len(sys.argv) > 1 else "sheets")   # folder holding all_sheets/ (with _key.json, batch_*/verdicts.txt)
FR = Path(r"E:\Video\night_files_mounting_frames")
OUT = Path(r"E:\Video\night_files_claude_mounting")
items = {it["id"]: it for it in json.load(open(FR / "_review" / "review.json", encoding="utf-8"))["items"]}

verdict = {}                                     # segment id -> (mounting, sure, source)
p = pd.read_csv(FR / "_review" / "claude_pilot.csv")
for r in p.itertuples():
    verdict[r.id] = (bool(r.claude), bool(r.sure), "pilot")
key = json.load(open(S / "all_sheets" / "_key.json", encoding="utf-8"))
missing = []
for f in sorted(glob.glob(str(S / "all_sheets" / "batch_*" / "verdicts.txt"))):
    for line in open(f, encoding="utf-8"):
        line = line.strip().lstrip("#")
        if ":" not in line:
            continue
        n, v = line.split(":", 1); v = v.strip()
        if n.strip() in key and v[:1] in "01":
            verdict[key[n.strip()]["id"]] = (v[0] == "1", not v.endswith("?"), Path(f).parent.name)
det = [i for i, it in items.items() if it["kind"] == "detected"]
missing = [i for i in det if i not in verdict]
print("detected segments", len(det), "judged", sum(i in verdict for i in det), "missing", len(missing))

OUT.mkdir(parents=True, exist_ok=True)
rows, n_img = [], 0
for i in det:
    if i not in verdict:
        continue
    m, sure, src = verdict[i]
    it = items[i]; a, b = it["seg"]
    rows.append([it["video"], f"{a}-{b}", int(m), "확신" if sure else "애매", src, it["peak"]])
    if not m:
        continue
    folder = FR / Path(it["video"]).with_suffix("")
    prefix = "_".join(Path(it["video"]).with_suffix("").parts)
    for k in range(a, b + 1):
        src_img = folder / f"f{k:04d}.jpg"
        if src_img.exists():
            dst = OUT / f"{prefix}_f{k:04d}.jpg"
            if not dst.exists():
                shutil.copy2(src_img, dst)
            n_img += 1
with open(OUT / "_claude_segments.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["video", "segment", "claude_mounting", "certainty", "source", "detector_peak"]); w.writerows(rows)
d = pd.DataFrame(rows, columns=["video", "seg", "m", "cert", "src", "peak"])
print("segments mounting", int(d.m.sum()), "of", len(d), "| sure", int(((d.m == 1) & (d.cert == "확신")).sum()),
      "| unsure", int(((d.m == 1) & (d.cert == "애매")).sum()), "| images copied", n_img)
print(d.groupby("src").m.agg(["size", "mean"]).round(2).to_string())
