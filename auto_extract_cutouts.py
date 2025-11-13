import cv2
import numpy as np
import os
from pathlib import Path
from PIL import Image
import argparse
from tqdm import tqdm
import csv


def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)


def expand_bbox(x, y, w, h, img_w, img_h, pad=25):
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(img_w, x + w + pad)
    y1 = min(img_h, y + h + pad)
    return x0, y0, x1 - x0, y1 - y0


def grabcut_mask(img, rect):
    mask = np.zeros(img.shape[:2], np.uint8)
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    x, y, w, h = rect
    cv2.grabCut(img, mask, (x, y, w, h), bgdModel, fgdModel, 4, cv2.GC_INIT_WITH_RECT)
    fg_mask = np.where((mask == 2) | (mask == 0), 0, 1).astype("uint8")
    return fg_mask


def refine(mask):
    kernel = np.ones((4, 4), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def save_png(rgb, alpha, out_path):
    b, g, r = cv2.split(rgb)
    alpha = (alpha * 255).astype(np.uint8)
    rgba = cv2.merge([b, g, r, alpha])
    Image.fromarray(cv2.cvtColor(rgba, cv2.COLOR_BGRA2RGBA)).save(out_path)


def extract_from_image(img_path, out_dir, idx_start, min_area=1800):
    img = cv2.imread(str(img_path))
    if img is None: return 0
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 140)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > min_area]

    count = 0
    idx = idx_start

    for c in contours:
        x, y, w0, h0 = cv2.boundingRect(c)
        x2, y2, w2, h2 = expand_bbox(x, y, w0, h0, w, h, pad=30)
        crop = img[y2:y2 + h2, x2:x2 + w2]

        try:
            m = grabcut_mask(crop, (0, 0, crop.shape[1] - 1, crop.shape[0] - 1))
        except:
            continue

        m = refine(m)

        if m.sum() < 200: continue

        out_path = out_dir / f"obj_{idx:04d}.png"
        save_png(crop, m, out_path)
        idx += 1
        count += 1

    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--out_dir", default="objects_detected")
    parser.add_argument("--min_area", type=int, default=1800)
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    imgs = [p for p in in_dir.glob("*") if p.suffix.lower() in [".jpg", ".jpeg", ".png"]]
    idx = 0
    total = 0

    for imgp in tqdm(imgs):
        c = extract_from_image(imgp, out_dir, idx, args.min_area)
        idx += c
        total += c

    print(f"\nDONE. Extracted {total} object cutouts.")
    print("Check folder:", out_dir)


if __name__ == "__main__":
    main()

