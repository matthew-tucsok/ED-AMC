"""Turn the trained student into the file the mapper loads. Usage: export.py <in.pt> <out.onnx>   (needs torch and onnx)"""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from net import Net


class Wrapped(torch.nn.Module):
    """uint8 BGR in, two uint8 maps out: less to copy between GPU and CPU."""
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, x):                                     # 416 x 1024 x 3, uint8
        y = self.n(x.permute(2, 0, 1)[None].float() / 255)
        return (torch.sigmoid(y[0]) * 255 + 0.5).to(torch.uint8)


n = Net(); n.load_state_dict(torch.load(sys.argv[1], map_location="cpu", weights_only=True)); n.eval()
torch.onnx.export(Wrapped(n), torch.zeros(416, 1024, 3, dtype=torch.uint8), sys.argv[2], input_names=["image"], output_names=["maps"], opset_version=17, dynamo=False)
print("written", Path(sys.argv[2]).stat().st_size // 1024, "KB")
