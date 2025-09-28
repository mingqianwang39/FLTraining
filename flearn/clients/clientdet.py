# flearn/clients/clientdet.py
from typing import Dict, Any, Iterable
import torch

class DetectionClient:
    """
    每个客户端持有自己的 DataLoader，完成本地若干 epoch 训练并返回最新模型权重。
    """
    def __init__(self, cid: int, device: torch.device, loader, optimizer_name: str, lr: float):
        self.cid = cid
        self.device = device
        self.loader = loader
        self.optimizer_name = optimizer_name
        self.lr = lr

    def _build_optimizer(self, model: torch.nn.Module):
        if self.optimizer_name.lower() == "sgd":
            return torch.optim.SGD(model.parameters(), lr=self.lr, momentum=0.9, weight_decay=1e-4)
        elif self.optimizer_name.lower() in ["adamw", "adam"]:
            return torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
        else:
            raise ValueError(f"Unsupported optimizer: {self.optimizer_name}")

    def train_local(self, model: torch.nn.Module, local_epochs: int) -> Dict[str, Any]:
        model.train()
        model.to(self.device)
        optimizer = self._build_optimizer(model)

        for _ in range(local_epochs):
            for images, targets in self.loader:
                images = [img.to(self.device) for img in images]
                targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
                optimizer.zero_grad()
                losses.backward()
                optimizer.step()

        # 返回最新权重
        return {k: v.cpu() for k, v in model.state_dict().items()}
