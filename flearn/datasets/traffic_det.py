# flearn/datasets/traffic_det.py
import os
import random
from typing import List, Optional, Tuple

import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision
from torchvision.transforms.functional import to_tensor

def _xywh_to_xyxy(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]

class CocoTrafficDataset(torchvision.datasets.CocoDetection):
    """
    兼容 COCO 标注的交通检测数据集（如 BDD100K 转 COCO）。
    支持“类别白名单”以仅保留部分类别，减小任务规模。
    """
    def __init__(self, img_folder: str, ann_file: str, transforms=None, class_whitelist: Optional[List[str]] = None):
        super().__init__(img_folder, ann_file)
        self._transforms = transforms

        # 类别映射（name <-> id）
        all_cat_ids = self.coco.getCatIds()
        all_cats = self.coco.loadCats(all_cat_ids)
        name_to_id = {c["name"]: c["id"] for c in all_cats}

        # 处理类别白名单
        if class_whitelist:
            allow_ids = set()
            for x in class_whitelist:
                x = x.strip()
                if not x:
                    continue
                if x.isdigit():
                    allow_ids.add(int(x))
                elif x in name_to_id:
                    allow_ids.add(name_to_id[x])
            if allow_ids:
                cat_ids = [cid for cid in all_cat_ids if cid in allow_ids]
            else:
                cat_ids = sorted(all_cat_ids)
        else:
            cat_ids = sorted(all_cat_ids)

        self.category_ids = sorted(cat_ids)
        self.allowed_cat_ids = set(self.category_ids)
        # 连续标签 [1..K]（0 保留给背景）
        self.catid_to_contiguous = {cid: i + 1 for i, cid in enumerate(self.category_ids)}
        self.num_classes = max(2, len(self.category_ids) + 1)  # 至少包含背景+1类

    def __getitem__(self, idx):
        img, anns = super().__getitem__(idx)
        if not torch.is_tensor(img):
            img = to_tensor(img)

        boxes, labels, area, iscrowd = [], [], [], []
        for a in anns:
            if "bbox" not in a:
                continue
            # 仅保留白名单内的标注
            if self.allowed_cat_ids and a.get("category_id") not in self.allowed_cat_ids:
                continue
            bbox = _xywh_to_xyxy(a["bbox"])
            boxes.append(bbox)
            cid = a.get("category_id", 1)
            labels.append(self.catid_to_contiguous.get(cid, 1))
            area.append(a.get("area", (bbox[2]-bbox[0])*(bbox[3]-bbox[1])))
            iscrowd.append(a.get("iscrowd", 0))

        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
            "image_id": torch.tensor(self.ids[idx], dtype=torch.int64),
            "area": torch.as_tensor(area, dtype=torch.float32) if area else torch.zeros((0,), dtype=torch.float32),
            "iscrowd": torch.as_tensor(iscrowd, dtype=torch.int64) if iscrowd else torch.zeros((0,), dtype=torch.int64),
        }

        if self._transforms is not None:
            img, target = self._transforms(img, target)
        return img, target

def collate_fn(batch):
    return tuple(zip(*batch))

def build_bdd100k_dataset(root: str, split: str = "val", ann_file: Optional[str] = None, class_whitelist: Optional[List[str]] = None) -> CocoTrafficDataset:
    """
    root/
      images/{train,val}/*.jpg
      annotations/bdd100k_labels_images_det_coco_{train,val}.json
    """
    if ann_file is None:
        assert split in ["train", "val", "test"], "split must be train/val/test"
        ann_file = os.path.join(root, "annotations", f"bdd100k_labels_images_det_coco_{split}.json")
    img_dir = os.path.join(root, "images", split)
    return CocoTrafficDataset(img_dir, ann_file, transforms=None, class_whitelist=class_whitelist)

# ---------- 抽样工具 ----------

def _choose_subset_indices(
    N: int,
    limit: int = 0,
    fraction: float = 0.0,
    every_k: int = 0,
    seed: int = 0
) -> List[int]:
    """
    返回子集索引。
    应用顺序：步进(every_k) -> 比例(fraction) -> 上限(limit)
    """
    idxs = list(range(N))
    if every_k and every_k > 1:
        idxs = idxs[::every_k]

    if fraction and 0 < fraction < 1:
        rng = random.Random(seed)
        n = max(1, int(len(idxs) * fraction))
        idxs = sorted(rng.sample(idxs, n))

    if limit and limit > 0 and limit < len(idxs):
        rng = random.Random(seed + 1)
        idxs = sorted(rng.sample(idxs, limit))

    return idxs

def federated_partition(num_clients: int, dataset_size: int, seed: int = 0) -> List[List[int]]:
    """
    简单 IID 划分：把样本均匀随机分给 num_clients 个客户端。
    """
    num_clients = max(1, min(num_clients, dataset_size))
    rnd = random.Random(seed)
    indices = list(range(dataset_size))
    rnd.shuffle(indices)
    splits = []
    per = max(1, dataset_size // num_clients)
    for i in range(num_clients):
        start = i * per
        end = (i + 1) * per if i < num_clients - 1 else dataset_size
        splits.append(indices[start:end])
    return splits

def build_federated_dataloaders_for_detection(
    root: str,
    clients_per_round: int,
    batch_size: int,
    num_workers: int = 2,
    seed: int = 0,
    use_toy: bool = False,
    # 下面是“缩小数据规模”的关键参数：
    train_limit: int = 0,
    val_limit: int = 0,
    train_fraction: float = 0.0,
    val_fraction: float = 0.0,
    every_k: int = 0,
    class_whitelist: Optional[List[str]] = None
) -> Tuple[List[DataLoader], DataLoader, int, List[int]]:
    """
    返回：client_loaders, val_loader, num_classes(含背景), category_ids(原始 COCO id 列表)
    """
    if use_toy:
        toy_root = os.path.join(root, "toy") if not root.endswith("toy") else root
        train_ann = os.path.join(toy_root, "annotations_train.json")
        val_ann = os.path.join(toy_root, "annotations_val.json")
        train_ds = CocoTrafficDataset(os.path.join(toy_root, "images", "train"), train_ann, class_whitelist=class_whitelist)
        val_ds   = CocoTrafficDataset(os.path.join(toy_root, "images", "val"),   val_ann,   class_whitelist=class_whitelist)
    else:
        train_ds = build_bdd100k_dataset(root, split="train", class_whitelist=class_whitelist)
        val_ds   = build_bdd100k_dataset(root, split="val",   class_whitelist=class_whitelist)

    # ---- 训练/验证子集抽样 ----
    train_idxs = _choose_subset_indices(len(train_ds), limit=train_limit, fraction=train_fraction, every_k=every_k, seed=seed)
    val_idxs   = _choose_subset_indices(len(val_ds),   limit=val_limit,   fraction=val_fraction,   every_k=every_k, seed=seed)

    train_ds_small = Subset(train_ds, train_idxs)
    val_ds_small   = Subset(val_ds,   val_idxs)

    # ---- 联邦划分 ----
    num_clients = max(1, min(clients_per_round, len(train_ds_small)))
    parts = federated_partition(num_clients, len(train_ds_small), seed=seed)

    client_loaders = []
    for idxs in parts:
        if len(idxs) == 0:
            idxs = [random.randrange(len(train_ds_small))]
        sub = Subset(train_ds_small, idxs)
        loader = DataLoader(sub, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=collate_fn)
        client_loaders.append(loader)

    val_loader = DataLoader(val_ds_small, batch_size=1, shuffle=False, num_workers=num_workers, collate_fn=collate_fn)
    # 类别数以“训练集封装后的数据集”为准
    base_ds = getattr(train_ds_small, 'dataset', train_ds)
    num_classes = base_ds.num_classes
    return client_loaders, val_loader, num_classes, base_ds.category_ids
