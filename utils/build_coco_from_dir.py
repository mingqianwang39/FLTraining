#!/usr/bin/env python3
# utils/build_coco_from_dir.py
import argparse, json, os, glob, sys
from collections import defaultdict
from typing import Dict, List, Tuple, Any, Optional

try:
    from PIL import Image
    HAS_PIL = True
except Exception:
    HAS_PIL = False

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

def _is_labelme(obj: Dict[str, Any]) -> bool:
    return "shapes" in obj and isinstance(obj["shapes"], list)

def _is_coco_piece(obj: Dict[str, Any]) -> bool:
    return ("images" in obj and isinstance(obj["images"], list)) or \
           ("annotations" in obj and isinstance(obj["annotations"], list))

def _find_image_file(images_dir: str, stem: str) -> Optional[str]:
    for ext in IMG_EXTS:
        p = os.path.join(images_dir, stem + ext)
        if os.path.isfile(p):
            return p
    # 容忍原文件名包含扩展名
    p = os.path.join(images_dir, stem)
    if os.path.isfile(p):
        return p
    return None

def _bbox_from_points(pts: List[List[float]]) -> List[float]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x1, y1, x2, y2 = float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))
    w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
    return [x1, y1, w, h]

def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _discover_labels_from_labelme_dir(ann_dir: str) -> List[str]:
    labels = set()
    for jf in glob.glob(os.path.join(ann_dir, "*.json")):
        try:
            obj = _load_json(jf)
        except Exception:
            continue
        if not _is_labelme(obj):
            continue
        for sh in obj.get("shapes", []):
            lab = str(sh.get("label", "")).strip()
            if lab:
                # 规范化：截断诸如 "car:occluded" 到 "car"
                lab = lab.split(":")[0]
                labels.add(lab)
    return sorted(labels)

def _discover_labels_union(dirs: List[str]) -> List[str]:
    all_labels = set()
    for d in dirs:
        if os.path.isdir(d):
            for s in _discover_labels_from_labelme_dir(d):
                all_labels.add(s)
    return sorted(all_labels)

def _image_hw(img_path: str, fallback_w: int = 0, fallback_h: int = 0) -> Tuple[int, int]:
    if HAS_PIL and os.path.isfile(img_path):
        try:
            with Image.open(img_path) as im:
                w, h = im.size
                return int(w), int(h)
        except Exception:
            pass
    return int(fallback_w), int(fallback_h)

def build_from_labelme(
    images_dir: str, ann_dir: str, out_json: str, cat_names: List[str]
):
    cat2id = {n: i+1 for i, n in enumerate(cat_names)} if cat_names else {}
    images, annotations = [], []
    ann_id = 1
    img_id = 1

    json_files = sorted(glob.glob(os.path.join(ann_dir, "*.json")))
    if not json_files:
        raise FileNotFoundError(f"No .json in {ann_dir}")

    # 若类别表为空，现场收集
    if not cat2id:
        cat_names = _discover_labels_from_labelme_dir(ann_dir)
        cat2id = {n: i+1 for i, n in enumerate(cat_names)}

    for jf in json_files:
        obj = _load_json(jf)
        if not _is_labelme(obj):
            # 非 labelme，跳过，可能是 COCO 片段，给另一流程处理
            continue

        # 尝试找到对应图片
        img_path = None
        if "imagePath" in obj:
            # 直接用该字段
            candidate = obj["imagePath"]
            # 如果 imagePath 是文件名而非绝对路径
            img_path = candidate if os.path.isabs(candidate) else os.path.join(images_dir, candidate)
            if not os.path.isfile(img_path):
                # 再试：用 stem 去 images_dir 里搜
                stem = os.path.splitext(os.path.basename(candidate))[0]
                img_path = _find_image_file(images_dir, stem)
        else:
            # 用同名 stem 搜索
            stem = os.path.splitext(os.path.basename(jf))[0]
            img_path = _find_image_file(images_dir, stem)

        if img_path is None:
            # 没图也可以继续，但宽高就只能 0（不推荐）
            file_name = obj.get("imagePath", os.path.basename(jf).replace(".json", ".jpg"))
            w, h = int(obj.get("imageWidth", 0)), int(obj.get("imageHeight", 0))
        else:
            file_name = os.path.relpath(img_path, images_dir).replace("\\", "/")
            w, h = _image_hw(img_path, fallback_w=obj.get("imageWidth", 0), fallback_h=obj.get("imageHeight", 0))

        images.append({
            "id": img_id, "file_name": file_name, "width": w, "height": h
        })

        for sh in obj.get("shapes", []):
            lab = str(sh.get("label", "")).strip()
            if not lab:
                continue
            lab = lab.split(":")[0]
            if lab not in cat2id:
                # 新标签动态添加
                cat2id[lab] = max(cat2id.values(), default=0) + 1
            pts = sh.get("points", [])
            if isinstance(pts, list) and len(pts) >= 2:
                bbox = _bbox_from_points(pts)
                ann = {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cat2id[lab],
                    "bbox": bbox,
                    "area": float(bbox[2] * bbox[3]),
                    "iscrowd": 0
                }
                annotations.append(ann)
                ann_id += 1

        img_id += 1

    categories = [{"id": cid, "name": name, "supercategory": "object"} for name, cid in sorted(cat2id.items(), key=lambda x: x[1])]
    coco = {"images": images, "annotations": annotations, "categories": categories}
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(coco, f)
    print(f"[OK] Wrote COCO to {out_json}  (images={len(images)}, anns={len(annotations)}, cats={len(categories)})")

def build_from_coco_pieces(
    images_dir: str, ann_dir: str, out_json: str, cat_name_map: Dict[int, str] = None
):
    images, annotations = [], []
    ann_id = 1
    img_id = 1

    # 统一的 category id 映射：old_id/name -> new_id
    id2name: Dict[int, str] = {}
    name2id: Dict[str, int] = {}

    json_files = sorted(glob.glob(os.path.join(ann_dir, "*.json")))
    if not json_files:
        raise FileNotFoundError(f"No .json in {ann_dir}")

    for jf in json_files:
        obj = _load_json(jf)
        if not _is_coco_piece(obj):
            continue

        # 取文件名 / 尺寸
        file_name = None; w = h = 0
        if "images" in obj and obj["images"]:
            im = obj["images"][0]
            file_name = im.get("file_name")
            w, h = int(im.get("width", 0)), int(im.get("height", 0))
        elif "image" in obj:
            im = obj["image"]
            file_name = im.get("file_name")
            w, h = int(im.get("width", 0)), int(im.get("height", 0))

        if not file_name:
            # 尝试回推：用 json 同名
            stem = os.path.splitext(os.path.basename(jf))[0]
            img_path = _find_image_file(images_dir, stem)
            file_name = os.path.relpath(img_path, images_dir).replace("\\", "/") if img_path else stem
            if img_path:
                w, h = _image_hw(img_path, w, h)

        # 尺寸兜底
        if (w == 0 or h == 0) and file_name:
            img_path = os.path.join(images_dir, file_name)
            if os.path.isfile(img_path):
                w, h = _image_hw(img_path, w, h)

        images.append({
            "id": img_id, "file_name": file_name, "width": w, "height": h
        })

        # 类别映射
        local_id2name = {}
        if "categories" in obj:
            for c in obj["categories"]:
                cid = int(c["id"])
                cname = str(c.get("name", f"cat_{cid}"))
                local_id2name[cid] = cname
                if cid in id2name and id2name[cid] != cname:
                    # 冲突：以名称为准重新映射
                    pass
        # 合并标注
        for a in obj.get("annotations", []):
            old_cid = int(a.get("category_id", 1))
            cname = None
            if cat_name_map and old_cid in cat_name_map:
                cname = cat_name_map[old_cid]
            elif old_cid in local_id2name:
                cname = local_id2name[old_cid]
            else:
                cname = f"cat_{old_cid}"

            # 统一到全局 name2id
            if cname not in name2id:
                name2id[cname] = len(name2id) + 1
            new_cid = name2id[cname]

            # bbox 兜底（如果没有但有 segmentation）
            bbox = a.get("bbox")
            if bbox is None and "segmentation" in a and a["segmentation"]:
                seg = a["segmentation"][0]
                xs = seg[0::2]; ys = seg[1::2]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                bbox = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
            if bbox is None:
                continue

            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": new_cid,
                "bbox": [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])],
                "area": float(bbox[2] * bbox[3]),
                "iscrowd": int(a.get("iscrowd", 0))
            })
            ann_id += 1

        img_id += 1

    categories = [{"id": cid, "name": name, "supercategory": "object"} for name, cid in sorted(name2id.items(), key=lambda x: x[1])]
    coco = {"images": images, "annotations": annotations, "categories": categories}
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(coco, f)
    print(f"[OK] Wrote COCO to {out_json}  (images={len(images)}, anns={len(annotations)}, cats={len(categories)})")

def main():
    ap = argparse.ArgumentParser(description="Build a single COCO JSON from a dir of per-image JSONs (Labelme or COCO pieces).")
    ap.add_argument("--images", required=True, help="Images directory for this split (e.g., .../images/train)")
    ap.add_argument("--ann-dir", required=True, help="Directory containing per-image .json files for this split")
    ap.add_argument("--out", required=True, help="Output COCO json path for this split")
    ap.add_argument("--format", default="auto", choices=["auto", "labelme", "coco"], help="Force parse format or auto-detect")
    ap.add_argument("--union-dirs", nargs="*", default=[], help="Optional extra ann dirs to build union of categories (keep ids consistent across splits)")
    args = ap.parse_args()

    # 收集类别（仅 labelme 场景需要；COCO 片段会自带名字）
    cat_names = []
    if args.format in ["auto", "labelme"]:
        # 先看看当前目录是不是 labelme
        # 也把 union-dirs 考虑进去，保证跨 split 一致
        union_dirs = [args.ann_dir] + list(args.union_dirs)
        cat_names = _discover_labels_union(union_dirs)

    # 自动判别：看这个目录里第一份 json
    first_json = None
    for jf in sorted(glob.glob(os.path.join(args.ann_dir, "*.json"))):
        first_json = jf; break
    if first_json is None:
        raise FileNotFoundError(f"No .json under {args.ann_dir}")

    obj0 = _load_json(first_json)

    mode = args.format
    if mode == "auto":
        if _is_labelme(obj0):
            mode = "labelme"
        elif _is_coco_piece(obj0):
            mode = "coco"
        else:
            raise ValueError(f"Cannot detect json format for {first_json}")

    if mode == "labelme":
        if not cat_names:
            # 单目录收集
            cat_names = _discover_labels_from_labelme_dir(args.ann_dir)
        build_from_labelme(args.images, args.ann_dir, args.out, cat_names)
    else:
        build_from_coco_pieces(args.images, args.ann_dir, args.out, None)

if __name__ == "__main__":
    main()
