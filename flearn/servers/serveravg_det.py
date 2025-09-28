# flearn/servers/serveravg_det.py
from typing import List, Dict
import copy
import torch
from flearn.clients.clientdet import DetectionClient
from utils.eval_det import coco_map

def _average_state_dicts(sd_list: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    仅对浮点张量做平均；整型/布尔等非浮点张量直接拷贝第一份。
    """
    assert len(sd_list) > 0, "sd_list is empty"
    avg: Dict[str, torch.Tensor] = {}
    keys = sd_list[0].keys()
    for k in keys:
        v0 = sd_list[0][k]
        if torch.is_floating_point(v0):
            acc = v0.detach().clone().to(torch.float32)
            for i in range(1, len(sd_list)):
                acc += sd_list[i][k].detach().to(torch.float32)
            acc /= float(len(sd_list))
            avg[k] = acc.to(dtype=v0.dtype)
        else:
            # e.g., BatchNorm.num_batches_tracked (Long), 或者布尔开关等
            avg[k] = v0.detach().clone()
    return avg

class FedAvgDet:
    """
    目标检测版 FedAvg（支持小数据/子集 & 抽样评估）
    """
    def __init__(self, dataset_name: str, algorithm: str, model, batch_size: int, learning_rate: float, hyper_learning_rate: float,
                 L: int, num_glob_iters: int, local_epochs: int, optimizer: str, clients_per_round: int, rho: float, run_id: int,
                 client_loaders, val_loader, device: torch.device,
                 eval_every: int = 1, eval_limit: int = 0, eval_stride: int = 1):
        self.dataset_name = dataset_name
        self.algorithm = algorithm
        self.global_model = model
        self.batch_size = batch_size
        self.lr = learning_rate
        self.hyper_lr = hyper_learning_rate
        self.L = L
        self.num_glob_iters = num_glob_iters
        self.local_epochs = local_epochs
        self.optimizer = optimizer
        self.clients_per_round = clients_per_round
        self.rho = rho
        self.run_id = run_id
        self.val_loader = val_loader
        self.device = device

        self.eval_every = max(1, eval_every)
        self.eval_limit = eval_limit if eval_limit > 0 else None
        self.eval_stride = max(1, eval_stride)

        self.clients = [
            DetectionClient(cid=i, device=device, loader=ldr, optimizer_name=optimizer, lr=learning_rate)
            for i, ldr in enumerate(client_loaders)
        ]

    def train(self):
        for r in range(self.num_glob_iters):
            # 安全截断，避免 clients_per_round > 实际客户端数
            k = min(self.clients_per_round, len(self.clients))
            selected = self.clients[:k]

            global_sd = self.global_model.state_dict()
            updated_sds = []
            for c in selected:
                self.global_model.load_state_dict(global_sd, strict=True)
                sd = c.train_local(self.global_model, self.local_epochs)
                updated_sds.append(sd)

            new_global_sd = _average_state_dicts(updated_sds)
            self.global_model.load_state_dict(new_global_sd, strict=True)

            if (r + 1) % self.eval_every == 0:
                stats = coco_map(self.global_model, self.val_loader, self.device, max_images=self.eval_limit, stride=self.eval_stride)
                print(f"[Round {r+1}/{self.num_glob_iters}] COCO mAP: {stats['mAP']:.4f}, AP50: {stats['AP50']:.4f}, AP75: {stats['AP75']:.4f}")

    def test(self):
        stats = coco_map(self.global_model, self.val_loader, self.device, max_images=self.eval_limit, stride=self.eval_stride)
        print(f"[Final Test] COCO mAP: {stats['mAP']:.4f}, AP50: {stats['AP50']:.4f}, AP75: {stats['AP75']:.4f}")
