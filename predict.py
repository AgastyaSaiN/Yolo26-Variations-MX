"""Runs one of the converted .tflite models on a video, a picture or a folder of pictures and draws the result. It reads the model output the right way
(this is the reference for any other program that uses the models).

    python predict.py --model results/abcd123/models/abcd123_m3_pc.tflite --source video.mp4
    python predict.py --model ... --source picture.jpg
    python predict.py --model ... --source folder_with_pictures/ --out annotated/

Options: --conf 0.25 (minimum confidence)  --iou 0.45 (overlap for removing duplicates)  --out (file or folder; default: next to the source, name + _pred)
         --task obb|detect and --nc N  only if the model was not made by this tool (otherwise they are read from results/<name>/work/layout.json)

How the model output must be read (what the tool's models give):
  - input : 1 x S x S x 3, RGB, values 0-1, the picture letterboxed (aspect ratio kept, grey border) to S x S
  - output: ONE array of shape [1, 4 + nc (+ 1 for an OBB model), number of positions]; each position is a candidate box:
            x_center, y_center, width, height  as fractions 0-1 of S  (multiply by S),
            then nc class scores (0-1; there is NO separate objectness),
            and for an OBB (rotated box) model one more value: the angle in radians. It is NOT a class score.
  - there is no NMS inside the model: duplicates are removed afterwards (here: rotated NMS for OBB, normal NMS for detect).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
import yolo_io  # noqa: E402
from tflite_run import Model  # noqa: E402

COLORS = [(0, 200, 0), (0, 140, 255), (255, 100, 0), (200, 0, 200), (0, 200, 200), (60, 60, 255)]


def model_info(path, task, nc):
    """task / nc from the layout.json the tool wrote next to the models (results/<name>/work), unless given."""
    card = Path(path).with_suffix(".json")
    if card.exists():
        d = json.loads(card.read_text())
        task, nc = task or d["task"], nc or d["n_classes"]
    lay = Path(path).resolve().parent.parent / "work" / "layout.json"
    if lay.exists() and not (task and nc):
        d = json.loads(lay.read_text())
        task, nc = task or d["task"], nc or d["nc"]
    if not task or not nc:
        sys.exit("This model was not found next to a layout.json: give --task obb|detect and --nc <number of classes>.")
    return task, nc


def draw(frame, dets, task, names):
    for d in dets:
        if task == "obb":
            cx, cy, w, h, a, s, k = d
            pts = yolo_io.obb_corners(cx, cy, w, h, a).astype(np.int32)
            cv2.polylines(frame, [pts], True, COLORS[int(k) % len(COLORS)], 2)
            org = tuple(pts[pts[:, 1].argmin()])
        else:
            x1, y1, x2, y2, s, k = d
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), COLORS[int(k) % len(COLORS)], 2)
            org = (int(x1), int(y1))
        label = f"{names[int(k)] if names and int(k) < len(names) else int(k)} {s:.2f}"
        cv2.putText(frame, label, (org[0], max(org[1] - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(frame, label, (org[0], max(org[1] - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--task", choices=["obb", "detect"], default="")
    ap.add_argument("--nc", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    task, nc = model_info(a.model, a.task, a.nc)
    lay = Path(a.model).resolve().parent.parent / "work" / "layout.json"
    names = json.loads(lay.read_text()).get("names") if lay.exists() else None
    m = Model(a.model, a.threads, nc + (1 if task == "obb" else 0))
    size = int(m.inp["shape"][1])
    src = Path(a.source)

    def run(frame):
        lb, r, pad = yolo_io.letterbox(frame, size)
        raw = m(yolo_io.to_input(lb))
        if task == "obb":
            return yolo_io.decode_obb(raw, nc, size, a.conf, a.iou, r, pad)
        return yolo_io.decode(raw, nc, size, a.conf, a.iou, r, pad, frame.shape[:2])

    times, counts = [], []
    if src.is_dir() or src.suffix.lower() in yolo_io.IMG_EXT:
        files = yolo_io.list_images(src) if src.is_dir() else [src]
        out = Path(a.out) if a.out else (src / "predictions" if src.is_dir() else src.with_name(src.stem + "_pred.png"))
        if src.is_dir():
            out.mkdir(parents=True, exist_ok=True)
        for f in files:
            img = yolo_io.read_image(f)
            if img is None:
                continue
            t = time.perf_counter(); d = run(img); times.append(time.perf_counter() - t); counts.append(len(d))
            dst = out / (f.stem + "_pred.png") if src.is_dir() else out
            cv2.imencode(".png", draw(img, d, task, names))[1].tofile(str(dst))
        print(f"{len(times)} pictures done -> {out}")
    else:
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            sys.exit(f"Cannot open the video {src}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = Path(a.out) if a.out else src.with_name(src.stem + "_pred.mp4")
        vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.perf_counter(); d = run(frame); times.append(time.perf_counter() - t); counts.append(len(d))
            vw.write(draw(frame, d, task, names))
        cap.release(); vw.release()
        print(f"{len(times)} frames done -> {out}")
    if times:
        print(f"model {Path(a.model).name} ({task}, {nc} class{'es' if nc != 1 else ''}, input {size}): {np.mean(times) * 1e3:.1f} ms per frame including decoding; "
              f"{np.mean(counts):.1f} detections per frame (min {min(counts)}, max {max(counts)})")


if __name__ == "__main__":
    main()
