"""Downloads N COCO val2017 pictures (fixed random subset) and writes YOLO-format labels (80 contiguous classes). 
    python lib/make_coco_testset.py --ann instances_val2017.json --out data/coco_val500 --n 500"""
import argparse, json, random, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--ann", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=500)
a = ap.parse_args()
d = json.load(open(a.ann, encoding="utf8"))
cats = sorted(c["id"] for c in d["categories"]); cmap = {c: i for i, c in enumerate(cats)}
imgs = sorted(d["images"], key=lambda x: x["id"]); random.Random(0).shuffle(imgs); imgs = imgs[:a.n]
by = {}
for an in d["annotations"]:
    if not an.get("iscrowd"): by.setdefault(an["image_id"], []).append(an)
out = Path(a.out); (out / "images/val").mkdir(parents=True, exist_ok=True); (out / "labels/val").mkdir(parents=True, exist_ok=True)
def get(im):
    f = out / "images/val" / im["file_name"]
    if not f.exists():
        urllib.request.urlretrieve("http://images.cocodataset.org/val2017/" + im["file_name"], f)
    W, H = im["width"], im["height"]
    lines = []
    for an in by.get(im["id"], []):
        x, y, w, h = an["bbox"]
        if w > 1 and h > 1: lines.append(f"{cmap[an['category_id']]} {(x+w/2)/W:.6f} {(y+h/2)/H:.6f} {w/W:.6f} {h/H:.6f}")
    (out / "labels/val" / im["file_name"].replace(".jpg", ".txt")).write_text("\n".join(lines))
with ThreadPoolExecutor(8) as ex: list(ex.map(get, imgs))
print(len(list((out / "images/val").glob("*.jpg"))), "pictures")
