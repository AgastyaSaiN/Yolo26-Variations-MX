"""Runs one .tflite file with the LiteRT interpreter (pip install ai-edge-litert); falls back to TensorFlow's interpreter if LiteRT is not installed.
Models with integer (int8) input or output are handled with the model's own scale and zero point."""
import numpy as np

try:
    from ai_edge_litert.interpreter import Interpreter
    RUNTIME = "LiteRT"
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter
    RUNTIME = "TensorFlow Lite"


class Model:
    """One .tflite model. Calling it gives the raw candidates as (N, rows): x, y, w, h (0-1), the class scores and, for an OBB model, the angle (radians) as the LAST column.
    New OBB models have two outputs (output 0: boxes + class scores, output 1: the angle); older ones have one output with the angle included. Both work."""

    def __init__(self, path, threads=4, nc=80):
        self.it = Interpreter(model_path=str(path), num_threads=threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        outs = self.it.get_output_details()
        angle = [o for o in outs if len(o["shape"]) == 3 and o["shape"][1] == 1]         # the angle output: exactly one row
        main = [o for o in outs if o not in angle] or outs
        self.out, self.angle = main[0], (angle[0] if angle and len(outs) > 1 else None)
        self.nc = nc

    def _get(self, d):
        y = self.it.get_tensor(d["index"])
        if d["dtype"] != np.float32:
            scale, zero = d["quantization"]
            y = (y.astype(np.float32) - zero) * scale
        return y

    def __call__(self, x_nchw):
        v = np.ascontiguousarray(x_nchw.transpose(0, 2, 3, 1), dtype=np.float32)
        d = self.inp
        if d["dtype"] != np.float32:
            scale, zero = d["quantization"]
            info = np.iinfo(d["dtype"])
            v = np.clip(np.round(v / scale) + zero, info.min, info.max).astype(d["dtype"])
        self.it.set_tensor(d["index"], v)
        self.it.invoke()
        y = self._get(self.out)
        y = y.reshape(y.shape[1], -1).T
        if self.angle is not None:
            y = np.concatenate([y, self._get(self.angle).reshape(1, -1).T], 1)
        return y
