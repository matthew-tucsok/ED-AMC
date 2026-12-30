"""Turn the trained panel reader into the file the mapper loads. Usage: export_range.py <in.pt> <out.onnx>"""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from rangenet import Reader


class Wrapped(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, x):
        return self.n(x).softmax(1)


n = Reader(); n.load_state_dict(torch.load(sys.argv[1], map_location="cpu", weights_only=True)); n.eval()
torch.onnx.export(Wrapped(n), torch.zeros(3, 32, 116, dtype=torch.uint8), sys.argv[2], input_names=["rows"], output_names=["p"], dynamic_axes={"rows": {0: "n"}, "p": {0: "n"}}, opset_version=17, dynamo=False)
print("written", Path(sys.argv[2]).stat().st_size // 1024, "KB")
