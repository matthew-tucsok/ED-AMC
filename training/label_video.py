"""Teacher for recorded flights: SAM2 outlines for evenly spread frames, also of big and unlit rocks. Needs torch + sam2.
Usage: label_video.py <recordings folder> <output folder> <checkpoint> <tag=frames> ...     Resumes where it stopped.
Writes <tag>_<frame>.png (canopy part, 1024x416) and .npz (masks)."""
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.build_sam import build_sam2

rec, out, ck = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
todo = []
for a in sys.argv[4:]:
    tag, n = a.split("=")
    f = next(rec.glob(f"*_{tag}.mp4"))
    m = int(cv2.VideoCapture(str(f)).get(cv2.CAP_PROP_FRAME_COUNT))
    todo += [(tag, f, int(i)) for i in np.linspace(m * 0.01, m * 0.99, int(n))]
todo = [todo[i] for i in np.random.default_rng(0).permutation(len(todo))]          # any early stop still leaves a balanced set
g = SAM2AutomaticMaskGenerator(build_sam2("configs/sam2.1/sam2.1_hiera_s.yaml", ck, device="cuda"), points_per_side=32, points_per_batch=64,
                               pred_iou_thresh=0.6, stability_score_thresh=0.8, box_nms_thresh=0.75, min_mask_region_area=60)
V = {}
for n, (tag, f, i) in enumerate(todo):
    p = out / f"{tag}_{i:05d}.npz"
    if p.exists():
        continue
    v = V.setdefault(tag, cv2.VideoCapture(str(f)))
    v.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, im = v.read()
    if not ok:
        continue
    im = im[:832]
    x = (255 * (im / 255.0) ** 0.55).astype(np.uint8)                              # unlit rock is nearly black
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        M = g.generate(x[..., ::-1].copy())
    cv2.imwrite(str(p.with_suffix(".png")), cv2.resize(im, (1024, 416), interpolation=cv2.INTER_AREA))
    m = np.array([cv2.resize(q["segmentation"].astype(np.uint8), (1024, 416), interpolation=cv2.INTER_NEAREST) for q in M], np.uint8).reshape(-1, 416 * 1024)
    np.savez_compressed(p, m=np.packbits(m, axis=1), iou=[q["predicted_iou"] for q in M], stab=[q["stability_score"] for q in M])
    if n % 20 == 0:
        print(time.strftime("%H:%M:%S"), n, len(todo), flush=True)
print("done")
