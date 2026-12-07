Put the YOLO26 .pt file(s) here (for example abcd123.pt). Detect and OBB (rotated box) models both work.
Each file becomes: FP32 baseline, M1, M2 and M3, each per-channel and per-tensor (7 TFLite files).
Only Ultralytics YOLO26 files. The image size stored in the file is kept (override with: python run.py --imgsz 640).
YOLOv5 files belong to the other tool: "Base pt conversions and testing".
