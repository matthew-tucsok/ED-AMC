"""Teacher: label frames with SAM2 (slow, offline). Needs an environment with torch + sam2.
Usage: label.py <frame cache> <output folder> <checkpoint>     Resumes where it stopped."""
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.build_sam import build_sam2

EVERY = dict(slow_arc_and_entry=6, stationary=25, planar_forward=4, perpendicular_forward=4, yaw_right=4, pitch_up=4, roll_clockwise=4)
root, out, ck = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
fs = [f for d in root.iterdir() for f in sorted(d.glob("*.jpg"))[::EVERY.get(d.name, 5)]]
fs = [fs[i] for i in np.random.default_rng(0).permutation(len(fs))]          # any early stop still leaves a balanced set
g = SAM2AutomaticMaskGenerator(build_sam2("configs/sam2.1/sam2.1_hiera_s.yaml", ck, device="cuda"), points_per_side=40, points_per_batch=64,
                               pred_iou_thresh=0.7, stability_score_thresh=0.85, box_nms_thresh=0.7, min_mask_region_area=60)
for n, f in enumerate(fs):
    p = out / f"{f.parent.name}_{f.stem}.npz"
    if p.exists():
        continue
    im = cv2.imread(str(f))[:832]
    x = np.clip(im.astype(np.float32) * 1.8, 0, 255).astype(np.uint8)
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        M = g.generate(x[..., ::-1].copy())
    m = np.array([cv2.resize(q["segmentation"].astype(np.uint8), (1024, 416), interpolation=cv2.INTER_NEAREST) for q in M], np.uint8).reshape(-1, 416 * 1024)
    np.savez_compressed(p, m=np.packbits(m, axis=1), iou=[q["predicted_iou"] for q in M], stab=[q["stability_score"] for q in M])
    if n % 20 == 0:
        print(n, len(fs), flush=True)
print("done")
