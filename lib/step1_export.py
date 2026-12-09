"""Step 1 (Ultralytics environment): YOLO26 .pt -> ONNX with the box coordinates rescaled to 0-1 (so the all-INT8 model M1 works).

    python lib/step1_export.py --pt models/pt/yolo26n.pt --work work/yolo26n

Writes work/<name>/<name>_norm.onnx (0-1 boxes) and layout.json (cut points for the M2/M3 designs).
The raw head output is used (end2end=False): the NMS-free top-k step mixes box, score and class numbers on one scale and is not suited to INT8.
"""
import argparse, json
from pathlib import Path
import onnx
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--pt", required=True)
ap.add_argument("--work", required=True)
ap.add_argument("--imgsz", type=int, default=0)
a = ap.parse_args()
pt, work = Path(a.pt), Path(a.work)
work.mkdir(parents=True, exist_ok=True)
y = YOLO(str(pt))
net = y.model.model
head = net[-1]
size = int(y.overrides.get("imgsz") or 640)
size = size[0] if isinstance(size, (list, tuple)) else size
size = a.imgsz or size
# the layers that feed the head are the neck outputs; the layers that feed the neck from the backbone (concat references to layers <= 10) are the backbone outputs
N = sorted(int(i) for i in head.f)
hi = len(net) - 1
neck_start = next(i for i, l in enumerate(net) if type(l).__name__ == "Upsample")      # first Upsample opens the neck
B = sorted({int(i) for l in net[neck_start:hi] for i in (l.f if isinstance(l.f, list) else [l.f]) if 0 <= int(i) < neck_start} | {neck_start - 1})
head.stride = head.stride.float() / size                                                # boxes become 0-1
# choose the raw head output on the model itself: the export option for it (end2end=...) differs between Ultralytics versions
try:
    head.end2end = False
except AttributeError:
    pass
if getattr(head, "end2end", False):                                                     # read-only in this version: drop the end-to-end branch
    for branch in ("one2one_cv2", "one2one_cv3", "one2one_cv4"):
        if hasattr(head, branch):
            delattr(head, branch)
tmp = y.export(format="onnx", imgsz=size, opset=13, simplify=False, device="cpu", verbose=False)
m = onnx.load(str(tmp)); m.ir_version = 9
name = pt.stem
onx = work / f"{name}_norm.onnx"
onnx.save(m, str(onx))
try:
    Path(tmp).unlink()          # Ultralytics writes its export next to the .pt; remove it
except OSError:
    pass
names = [y.names[i] for i in sorted(y.names)]
shape = [d.dim_value for d in m.graph.output[0].type.tensor_type.shape.dim]
rows = 4 + len(names) + (1 if y.task == "obb" else 0)
if len(shape) != 3 or shape[1] != rows or shape[2] <= rows:
    import sys, ultralytics
    onx.unlink()
    sys.exit(f"ERROR: the export has output shape {shape}, but the tool needs [1, {rows}, number of positions] (the raw head output). "
             f"Ultralytics version here: {ultralytics.__version__}. Do not continue with this export: every accuracy would be 0.")
lay = {"name": name, "task": y.task, "imgsz": size, "nc": len(names), "names": names, "B": B, "N": N, "head_layer": hi,
       "onnx_norm": onx.name, "box_scale": size, "output_shape": [d.dim_value for d in m.graph.output[0].type.tensor_type.shape.dim]}
(work / "layout.json").write_text(json.dumps(lay, indent=1))
print(json.dumps({k: v for k, v in lay.items() if k != "names"}))
