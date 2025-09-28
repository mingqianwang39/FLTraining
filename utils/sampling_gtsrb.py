# utils/sampling_gtsrb.py
import numpy as np
from collections import defaultdict
from typing import Dict, Set, List

def _labels_from_dataset(dataset) -> np.ndarray:
    # 通用方式：按 __getitem__ 取 label，避免依赖内部属性
    y = np.array([dataset[i][1] for i in range(len(dataset))], dtype=np.int64)
    return y

def gtsrb_iid(dataset, num_users: int, seed: int = 42) -> Dict[int, Set[int]]:
    """将数据平均随机分给每个客户端。"""
    rng = np.random.default_rng(seed)
    num_items = len(dataset) // num_users
    all_idxs = np.arange(len(dataset))
    rng.shuffle(all_idxs)
    dict_users = {i: set(all_idxs[i*num_items:(i+1)*num_items]) for i in range(num_users)}
    # 余数丢到前若干用户
    rem = len(dataset) - num_items * num_users
    for j in range(rem):
        dict_users[j].add(all_idxs[num_items*num_users + j])
    return dict_users

def gtsrb_noniid_dirichlet(dataset, num_users: int, alpha: float = 0.5,
                           min_per_client: int = 10, seed: int = 42) -> Dict[int, Set[int]]:
    """
    用 Dirichlet(α) 在 43 类上做 label-wise 分配，构造 Non-IID。
    alpha 越小越非独立同分布。保证每客户端至少 min_per_client 条样本。
    """
    rng = np.random.default_rng(seed)
    y = _labels_from_dataset(dataset)
    n_classes = int(y.max()) + 1  # 43
    # 每类的索引池
    class_idxs = [np.where(y == c)[0] for c in range(n_classes)]
    for c in range(n_classes):
        rng.shuffle(class_idxs[c])

    dict_users: Dict[int, List[int]] = {i: [] for i in range(num_users)}
    # 为每个类别按 Dirichlet 随机出一个 clients 的分配比例，然后切片分发
    for c in range(n_classes):
        idxs = class_idxs[c]
        if len(idxs) == 0:
            continue
        props = rng.dirichlet(np.repeat(alpha, num_users))
        # 转为每客户端的样本数（向下取整，最后一个补齐）
        counts = np.floor(props * len(idxs)).astype(int)
        # 防止全 0
        while counts.sum() == 0:
            counts = np.floor(rng.dirichlet(np.repeat(alpha, num_users)) * len(idxs)).astype(int)
        counts[-1] = len(idxs) - counts[:-1].sum()
        # 切分
        start = 0
        for i, cnt in enumerate(counts):
            if cnt > 0:
                dict_users[i].extend(idxs[start:start+cnt])
                start += cnt

    # 至少 min_per_client
    for i in range(num_users):
        if len(dict_users[i]) < min_per_client:
            # 从全局补齐
            need = min_per_client - len(dict_users[i])
            pool = np.setdiff1d(np.arange(len(dataset)), np.array(sum(dict_users.values(), []), dtype=int), assume_unique=False)
            take = rng.choice(pool, size=min(need, len(pool)), replace=False)
            dict_users[i].extend(take.tolist())

    return {i: set(v) for i, v in dict_users.items()}
