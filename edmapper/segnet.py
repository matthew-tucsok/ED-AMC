"""The trained asteroid segmenter (see training/). Runs on any DirectX 12 GPU through DirectML, or on the CPU if there is none."""
from pathlib import Path
import numpy as np

MODEL = Path(__file__).with_name("rocks.onnx")
ROWS, COLS = 416, 1024                  # part of the half-size frame it looks at


class SegNet:
    def __init__(self, path=MODEL, gpu=True):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.log_severity_level = 3
        o.intra_op_num_threads = 4
        have = ort.get_available_providers()
        want = [p for p in ("DmlExecutionProvider",) if gpu and p in have] + ["CPUExecutionProvider"]
        if want[0] == "DmlExecutionProvider":
            o.enable_mem_pattern = False
            o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        try:
            self.s = ort.InferenceSession(str(path), o, providers=want)
        except Exception:                       # broken driver, no DX12, ...
            self.s = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
        self.on = self.s.get_providers()[0].replace("ExecutionProvider", "")

    def __call__(self, half):
        """half: half-size BGR frame. Returns (rock probability, depth inside its own rock), both 416x1024 uint8."""
        y = self.s.run(None, {"image": np.ascontiguousarray(half[:ROWS])})[0]
        return y[0], y[1]


_net = None


def net():
    """The shared instance, or None when the model or the runtime is missing."""
    global _net
    if _net is None:
        try:
            _net = SegNet() if MODEL.exists() else False
        except Exception:
            _net = False
    return _net or None
