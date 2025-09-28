# flearn/servers/serverfedl_det.py
from typing import List, Dict
import copy
import torch
from flearn.clients.clientdet import DetectionClient
from utils.eval_det import coco_map

def _average_state_dicts(sd_list: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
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
            avg[k] = v0.detach().clone()
    return avg

class FEDLDet:
    """
    目标检测版 FEDL（近似实现，支持小数据/子集 & 抽样评估）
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

    def _interp(self, global_sd, avg_sd, alpha):
        """
        仅对浮点权重做 (1-alpha)*global + alpha*avg；
        对非浮点（Long/Bool 等）直接取 avg（或 global 均可，二者不会参与数学运算）。
        """
        new_sd = {}
        for k, gv in global_sd.items():
            av = avg_sd[k]
            if torch.is_floating_point(gv):
                new_sd[k] = ((1.0 - alpha) * gv.detach().to(torch.float32) +
                             alpha * av.detach().to(torch.float32)).to(dtype=gv.dtype)
            else:
                new_sd[k] = av.detach().clone()  # 也可改成 gv.detach().clone()
        return new_sd

    def train(self):
        for r in range(self.num_glob_iters):
            k = min(self.clients_per_round, len(self.clients))
            selected = self.clients[:k]

            global_sd = self.global_model.state_dict()
            updated_sds = []
            for c in selected:
                self.global_model.load_state_dict(global_sd, strict=True)
                sd = c.train_local(self.global_model, self.local_epochs)
                updated_sds.append(sd)

            avg_sd = _average_state_dicts(updated_sds)
            new_global_sd = self._interp(global_sd, avg_sd, self.hyper_lr)
            self.global_model.load_state_dict(new_global_sd, strict=True)

            if (r + 1) % self.eval_every == 0:
                stats = coco_map(self.global_model, self.val_loader, self.device, max_images=self.eval_limit, stride=self.eval_stride)
                print(f"[Round {r+1}/{self.num_glob_iters}] COCO mAP: {stats['mAP']:.4f}, AP50: {stats['AP50']:.4f}, AP75: {stats['AP75']:.4f}")

    def test(self):
        stats = coco_map(self.global_model, self.val_loader, self.device, max_images=self.eval_limit, stride=self.eval_stride)
        print(f"[Final Test] COCO mAP: {stats['mAP']:.4f}, AP50: {stats['AP50']:.4f}, AP75: {stats['AP75']:.4f}")
