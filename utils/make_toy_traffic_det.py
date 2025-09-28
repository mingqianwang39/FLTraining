# utils/make_toy_traffic_det.py
import os, json, random
import cv2
import numpy as np
from pathlib import Path


CLASSES = ["car", "bus", "person", "traffic light"]

def ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def draw_box(img, x, y, w, h, color):
    x, y, w, h = map(int, [x, y, w, h])
    cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)

def gen_split(split, num_images, rng, root):
    images_dir = os.path.join(root, "images", split)
    ensure_dir(images_dir)
    ann = {"images": [], "annotations": [], "categories": []}
    for i, name in enumerate(CLASSES, start=1):
        ann["categories"].append({"id": i, "name": name})

    ann_id = 1
    for i in range(num_images):
        W, H = 640, 384
        img = np.full((H, W, 3), 255, dtype=np.uint8)
        n_objs = rng.randint(1, 5)
        image_id = i + 1
        for _ in range(n_objs):
            cls_id = rng.randint(1, len(CLASSES))
            w, h = rng.randint(30, 120), rng.randint(30, 120)
            x = rng.randint(0, W - w - 1)
            y = rng.randint(0, H - h - 1)
            draw_box(img, x, y, w, h, (rng.randint(0,255), rng.randint(0,255), rng.randint(0,255)))
            ann["annotations"].append({
                "id": ann_id,
                "image_id": image_id,
                "category_id": cls_id,
                "bbox": [float(x), float(y), float(w), float(h)],
                "area": float(w*h),
                "iscrowd": 0
            })
            ann_id += 1
        fname = f"{image_id:06d}.jpg"
        cv2.imwrite(os.path.join(images_dir, fname), img)
        ann["images"].append({"file_name": fname, "id": image_id, "width": W, "height": H})

    ann_path = os.path.join(root, f"annotations_{split}.json")
    with open(ann_path, "w") as f:
        json.dump(ann, f)
    print(f"[Toy] Generated {split}: {num_images} images at {images_dir}, ann: {ann_path}")

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    root = str(PROJECT_ROOT / "data" / "traffic_det" / "toy")
    # root = os.path.join("data", "traffic_det", "toy")
    ensure_dir(root)
    rng = random.Random(0)
    gen_split("train", num_images=24, rng=rng, root=root)
    gen_split("val",   num_images=12, rng=rng, root=root)
    print("[Toy] Done.")
