# YOLO26 quantization (detect and OBB)

Put a YOLO26 `.pt` file in, get TFLite variants out, with a benchmark against the model's own FP32 baseline.
Same idea as the YOLOv5 tool ("Base pt conversions and testing"), separate folder because YOLO26 has a different network (attention block, dual head, no objectness) and needs the Ultralytics package.

```
abcd123.pt  -->  abcd123_fp32.tflite          baseline (same size, no quantization)
                 abcd123_m1_pc / _pt.tflite   M1: everything INT8
                 abcd123_m2_pc / _pt.tflite   M2: backbone INT8, neck and head float
                 abcd123_m3_pc / _pt.tflite   M3: backbone and neck INT8, head float
```
`pc` = per-channel, `pt` = per-tensor.

## Quick start
1. Copy the `.pt` file into **`put_pt_files_here`**.
2. Optional, for accuracy numbers (detect models): labelled test pictures into **`put_test_pictures_here`** (see its README.txt).
3. Optional, better INT8 quality: pictures like the real ones into **`put_calibration_pictures_here`**.
4. Check, then run:

| | Windows | Linux |
|---|---|---|
| check | double-click `CHECK_SETUP.bat` | `./CHECK_SETUP.sh` |
| run | double-click `RUN.bat` | `./RUN.sh` |

5. Open `results/index.html`; each model has `results/<name>/report.html`, `results.csv`, `models/*.tflite`, `ERROR.txt` if something failed.

Options: `python run.py --quick` (short trial), `--force` (redo), `--only abcd123`, `--skip-speed`, `--imgsz N`.

## Things to know
- **The network output is the raw head** (boxes scaled to 0-1 inside the model, class scores, for OBB also the angle). NMS is done outside the model. The NMS-free top-k output of YOLO26 is not used because it mixes numbers of different scales, which INT8 cannot hold.
- **OBB models**: rotated-box mAP is scored by `lib/yolo_io.py` (checked against Ultralytics' own validation: 0.756 vs 0.757 on 125 boxes). Test labels: one object per line, the four corners `x1 y1 x2 y2 x3 y3 x4 y4` (0-1 or pixels), optionally with the class number first, in a `.txt` named like the picture (next to it, or in `labels/` beside `images/`). Without a class number, and with more than one class in the model, boxes are scored without checking the class. Without such labels the report compares each variant with FP32 instead.
- **Test pictures per model**: put them in `put_test_pictures_here/<model name>/` (for example `put_test_pictures_here/yolo26n-obb/images/...` and `.../labels/...`). Pictures directly in `put_test_pictures_here` are used for every model.
- **Speed**: INT8 is not automatically faster. On the test laptop, yolo26n INT8 was about as fast as FP32 (size 3.5x smaller, memory down 30-40%). Always measure on the target device.
- **Time**: about 37 minutes to build the seven files of yolo26n, plus about 10 minutes of measuring.
- Interrupting is safe: start again and finished steps are skipped.

## Using the converted models in your own program
Every `.tflite` has a `.json` "model card" next to it (written in step 3): input size and preparation, what each output row means, and the value ranges measured on real pictures.
The output is the RAW head, one column per candidate box: `x y w h` (fractions 0-1 of the input size), the class score(s), and for OBB models the ANGLE in radians as the last row (it is not a class score).
There is no NMS inside the model. `predict.py` (video, picture or folder) and `lib/yolo_io.py` (`decode_obb`, `decode`) show the correct reading; a program that treats the angle row as a second class will draw many false "class 1" boxes.

```
python predict.py --model results/abcd123/models/abcd123_m3_pc.tflite --source video.mp4
```

## Three Python environments (one is enough if it has everything)
- export: torch, ultralytics, onnx (numpy 2.x is fine)
- tf: tensorflow 2.15.1, onnx2tf 1.28.8 (needs numpy 1.26.4)
- bench: numpy, opencv, pycocotools, psutil, pyyaml and LiteRT or TensorFlow
`CHECK_SETUP` finds a Python for each job (it also looks at `.venv*` folders here, in `../Day 2` and in `../Base pt conversions and testing`). To force one: set `YOLO26_PYTHON` (or `YOLO26_PYTHON_EXPORT`, `_TF`, `_BENCH`).

## Offline use
An offline package set for Linux has not been built for YOLO26 yet (the YOLOv5 tool has one).

## Folders
```
put_pt_files_here/  put_test_pictures_here/  put_calibration_pictures_here/   inputs
results/                                                                     outputs
lib/                                                                         the four steps
```
