# scripts/mask_to_yolo.py
import os
from pathlib import Path
from PIL import Image
import numpy as np

IMG_DIR = "dataset/yolo/images"
MASK_DIR = "dataset/yolo/masks"
OUT_DIR = "dataset/yolo/labels"

Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

for mfile in sorted(Path(MASK_DIR).glob("*.png")):
    img_name = mfile.stem + ".jpg"
    img_path = Path(IMG_DIR) / img_name
    if not img_path.exists():
        print("Missing image for", mfile); continue
    img = Image.open(img_path)
    w,h = img.size
    mask = np.array(Image.open(mfile))
    # ignore background 0
    objs = []
    for cls in sorted(np.unique(mask)):
        if cls == 0: continue
        ys, xs = np.where(mask == cls)
        if ys.size == 0: continue
        x_min = xs.min(); x_max = xs.max()
        y_min = ys.min(); y_max = ys.max()
        box_w = x_max - x_min + 1
        box_h = y_max - y_min + 1
        x_center = (x_min + x_max) / 2.0
        y_center = (y_min + y_max) / 2.0
        # normalize
        x_c_n = x_center / w
        y_c_n = y_center / h
        w_n = box_w / w
        h_n = box_h / h
        objs.append((int(cls)-1, x_c_n, y_c_n, w_n, h_n))  # YOLO class index starts at 0
    out_path = Path(OUT_DIR) / (mfile.stem + ".txt")
    with open(out_path, "w") as f:
        for o in objs:
            f.write(f"{o[0]} {o[1]:.6f} {o[2]:.6f} {o[3]:.6f} {o[4]:.6f}\n")
