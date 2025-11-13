# scripts/make_backgrounds.py
from PIL import Image
import os
from pathlib import Path
import random

SRC = "dataset/images/DJI_0583_cropped.jpg"
OUT = "backgrounds"
N = 20
SIZE = 1024  # will resize crops to 1024x1024

Path(OUT).mkdir(exist_ok=True, parents=True)
img = Image.open(SRC).convert("RGB")
W,H = img.size

for i in range(N):
    side = min(W,H, random.randint(int(min(W,H)*0.4), int(min(W,H)*0.9)))
    x = random.randint(0, max(0, W-side))
    y = random.randint(0, max(0, H-side))
    crop = img.crop((x,y,x+side,y+side)).resize((SIZE,SIZE), Image.LANCZOS)
    crop.save(os.path.join(OUT, f"bg_{i:03d}.jpg"), quality=90)
print("Saved backgrounds to", OUT)
