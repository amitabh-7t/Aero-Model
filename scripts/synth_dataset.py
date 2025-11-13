# scripts/synth_dataset.py  (Pillow 10+ compatible)
import os, random, argparse
from pathlib import Path
from PIL import Image, ImageEnhance
import numpy as np

# For Pillow >=10
RESAMPLE = Image.Resampling.LANCZOS

def ensure_dir(p): Path(p).mkdir(parents=True, exist_ok=True)

def random_transform(obj):
    scale = random.uniform(0.3, 1.0)
    nw = max(8, int(obj.width * scale))
    nh = max(8, int(obj.height * scale))
    obj = obj.resize((nw, nh), RESAMPLE)
    if random.random() < 0.5:
        obj = obj.transpose(Image.FLIP_LEFT_RIGHT)
    angle = random.uniform(-25, 25)
    obj = obj.rotate(angle, expand=True)
    return obj

def place_object(bg, mask_img, obj_img, class_id):
    bw, bh = bg.size
    ow, oh = obj_img.size

    if ow >= bw or oh >= bh:
        obj_img = obj_img.resize((bw//2, bh//2), RESAMPLE)
        ow, oh = obj_img.size

    x = random.randint(0, max(0, bw - ow))
    y = random.randint(0, max(0, bh - oh))

    bg.paste(obj_img, (x, y), obj_img)

    alpha = obj_img.split()[-1].point(lambda p: 255 if p > 0 else 0)
    class_mask_layer = Image.new("L", bg.size, 0)
    class_mask_layer.paste(alpha.point(lambda v: class_id), (x, y), alpha)
    mask_img.paste(class_mask_layer, (0, 0), class_mask_layer)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bg_dir", default="backgrounds")
    parser.add_argument("--obj_dir", default="objects_folder")
    parser.add_argument("--out_images", default="dataset/yolo/images")
    parser.add_argument("--out_masks", default="dataset/yolo/masks")
    parser.add_argument("--n", type=int, default=800)
    args = parser.parse_args()

    ensure_dir(args.out_images)
    ensure_dir(args.out_masks)

    classes = sorted([d for d in os.listdir(args.obj_dir)
                      if os.path.isdir(os.path.join(args.obj_dir, d))])
    class_map = {c: i+1 for i, c in enumerate(classes)}
    print("Classes:", class_map)

    bg_list = [os.path.join(args.bg_dir, f)
               for f in os.listdir(args.bg_dir)
               if f.lower().endswith(('.jpg', '.png'))]

    obj_pools = {
        c: [os.path.join(args.obj_dir, c, f)
            for f in os.listdir(os.path.join(args.obj_dir, c))
            if f.lower().endswith('.png')]
        for c in classes
    }

    for i in range(args.n):
        bg = Image.open(random.choice(bg_list)).convert("RGB")
        bg = bg.resize((1024, 1024), RESAMPLE)
        mask_img = Image.new("L", bg.size, 0)

        count_obj = random.randint(1, 4)
        for _ in range(count_obj):
            cls = random.choice(classes)
            pool = obj_pools[cls]
            if not pool:
                continue
            obj = Image.open(random.choice(pool)).convert("RGBA")
            obj = random_transform(obj)
            if random.random() < 0.6:
                obj = ImageEnhance.Brightness(obj).enhance(random.uniform(0.7, 1.3))
            place_object(bg, mask_img, obj, class_map[cls])

        img_p = os.path.join(args.out_images, f"syn_{i:05d}.jpg")
        mask_p = os.path.join(args.out_masks, f"syn_{i:05d}.png")

        bg.save(img_p, quality=90)
        mask_img.save(mask_p)

        if i % 50 == 0:
            print("Saved", i)

    print("Done.")
