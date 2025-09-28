# utils/eval_det.py
from typing import Dict, Optional
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import tempfile
import json

@torch.no_grad()
def coco_map(
    model: torch.nn.Module,
    val_loader,
    device: torch.device,
    max_images: Optional[int] = None,
    stride: int = 1
) -> Dict[str, float]:
    """
    COCO mAP 评估，支持抽样：
      - max_images: 最多评估多少张（None 表示全部）
      - stride:     每隔 stride 张取一张（>=1）
    """
    model.eval()
    model.to(device)

    # 兼容 Subset：拿到原始 Coco 对象以及“我们真正用于训练/保留的类别集”
    base_ds = getattr(val_loader.dataset, 'dataset', val_loader.dataset)
    coco_gt: COCO = base_ds.coco

    results = []
    seen = 0
    seen_img_ids = []  # 记录实际评估到的 image_id

    for i, (images, targets) in enumerate(val_loader):
        if stride and stride > 1 and (i % stride != 0):
            continue
        images = [img.to(device) for img in images]
        outputs = model(images)
        for out, tgt in zip(outputs, targets):
            image_id = int(tgt["image_id"].item())
            seen_img_ids.append(image_id)

            boxes = out.get("boxes", torch.empty(0)).cpu().tolist()
            scores = out.get("scores", torch.empty(0)).cpu().tolist()
            labels = out.get("labels", torch.empty(0)).cpu().tolist()

            for b, s, l in zip(boxes, scores, labels):
                x1, y1, x2, y2 = b
                w, h = x2 - x1, y2 - y1
                # 将连续标签映回原始 COCO 类别 id
                category_id = _contiguous_to_catid(base_ds, l)
                results.append({
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": [float(x1), float(y1), float(w), float(h)],
                    "score": float(s)
                })
        seen += 1
        if (max_images is not None) and (seen >= max_images):
            break

    if len(results) == 0:
        return {"mAP": 0.0, "AP50": 0.0, "AP75": 0.0}

    # —— 关键修复：保证 coco_gt.dataset 含有 'info' 字段，供 pycocotools 使用 ——
    if isinstance(getattr(coco_gt, "dataset", None), dict) and "info" not in coco_gt.dataset:
        coco_gt.dataset["info"] = {
            "description": "Auto-filled for pycocotools",
            "version": "1.0"
        }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=True) as f:
        json.dump(results, f)
        f.flush()
        coco_dt = coco_gt.loadRes(f.name)

    coco_eval = COCOeval(coco_gt, coco_dt, iouType='bbox')

    # 只在“我们保留的类别集”上评估，避免被其它类别拉低
    if hasattr(base_ds, "category_ids") and base_ds.category_ids:
        coco_eval.params.catIds = list(base_ds.category_ids)

    # 只在实际评估过的图像上计算（子集/抽样场景非常重要）
    if seen_img_ids:
        coco_eval.params.imgIds = sorted(set(seen_img_ids))

    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    stats = coco_eval.stats
    return {"mAP": float(stats[0]), "AP50": float(stats[1]), "AP75": float(stats[2])}


def _contiguous_to_catid(dataset, contiguous_label: int) -> int:
    # 背景0不会出现在预测中
    if hasattr(dataset, "catid_to_contiguous"):
        inv = {v: k for k, v in dataset.catid_to_contiguous.items()}
        return int(inv.get(contiguous_label, 1))
    return int(contiguous_label)
