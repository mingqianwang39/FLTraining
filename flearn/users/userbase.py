import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import json
from torch.utils.data import DataLoader
import numpy as np
import copy


class User:
    """
    Base class for users in federated learning.
    """

    def __init__(self, id, train_data, test_data, model, batch_size=0, learning_rate=0, hyper_learning_rate=0, L=0,
                 local_epochs=0):
        # from fedprox
        self.model = copy.deepcopy(model)
        self.id = id  # integer
        self.train_samples = len(train_data)
        self.test_samples = len(test_data)

        # batch size
        if batch_size == 0:
            self.batch_size = len(train_data)
        else:
            self.batch_size = batch_size

        self.learning_rate = learning_rate
        self.hyper_learning_rate = hyper_learning_rate
        self.L = L
        self.local_epochs = local_epochs

        # ----- DataLoaders -----
        # 训练打乱，评估不打乱
        self.trainloader = DataLoader(train_data, self.batch_size, shuffle=True)
        self.testloader = DataLoader(test_data, self.batch_size, shuffle=False)
        self.trainloaderfull = DataLoader(train_data, self.train_samples, shuffle=False)
        self.testloaderfull = DataLoader(test_data, self.test_samples, shuffle=False)

        self.iter_trainloader = iter(self.trainloader)
        self.iter_testloader = iter(self.testloader)

        # those parameters are for FEDL.
        self.local_model = copy.deepcopy(list(self.model.parameters()))
        self.server_grad = copy.deepcopy(list(self.model.parameters()))
        self.pre_local_grad = copy.deepcopy(list(self.model.parameters()))

        # 说明：self.loss 与 self.optimizer 一般由上层（Server 或具体 User 子类）注入
        # 这里只保持与原仓库一致的接口约定，不在此处创建。

    def set_parameters(self, model):
        for old_param, new_param, local_param in zip(self.model.parameters(), model.parameters(), self.local_model):
            old_param.data = new_param.data.clone()
            local_param.data = new_param.data.clone()
            if new_param.grad is not None:
                if old_param.grad is None:
                    old_param.grad = torch.zeros_like(new_param.grad)
                if local_param.grad is None:
                    local_param.grad = torch.zeros_like(new_param.grad)
                old_param.grad.data = new_param.grad.data.clone()
                local_param.grad.data = new_param.grad.data.clone()

    def get_parameters(self):
        for param in self.model.parameters():
            param.detach()
        return self.model.parameters()

    def clone_model_paramenter(self, param, clone_param):
        for p, cp in zip(param, clone_param):
            cp.data = p.data.clone()
            if p.grad is not None:
                if cp.grad is None:
                    cp.grad = torch.zeros_like(p.grad)
                cp.grad.data = p.grad.data.clone()
        return clone_param

    def get_updated_parameters(self):
        return self.local_weight_updated

    def update_parameters(self, new_params):
        for param, new_param in zip(self.model.parameters(), new_params):
            param.data = new_param.data.clone()
            if new_param.grad is not None:
                if param.grad is None:
                    param.grad = torch.zeros_like(new_param.grad)
                param.grad.data = new_param.grad.data.clone()

    def get_grads(self, grads):
        """
        在完整训练集上计算当前模型的梯度，并克隆到 grads。
        关键：确保处于 train() 模式，BN/Dropout 正常工作。
        """
        # ---- 关键：训练模式 ----
        self.model.train()

        # 上层应已设置 optimizer 与 loss
        self.optimizer.zero_grad(set_to_none=True)

        for x, y in self.trainloaderfull:
            output = self.model(x)
            loss = self.loss(output, y)
            loss.backward()

        # 克隆梯度到 grads（与原逻辑一致）
        self.clone_model_paramenter(self.model.parameters(), grads)
        return grads

    def test(self):
        """
        返回 (正确数量, 总样本数) —— 便于上层统一汇总为准确率
        """
        self.model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in self.testloaderfull:
                output = self.model(x)
                pred = torch.argmax(output, dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        return correct, total

    def train_error_and_loss(self):
        """
        返回 (正确数, 平均loss, 训练样本数)
        """
        self.model.eval()
        correct = 0
        loss_sum = 0.0
        with torch.no_grad():
            for x, y in self.trainloaderfull:
                output = self.model(x)
                pred = torch.argmax(output, dim=1)
                correct += (pred == y).sum().item()
                batch_loss = self.loss(output, y)  # 通常是 CE 的“平均”loss/批
                loss_sum += float(batch_loss.item()) * y.size(0)  # 还原到该批“总和”
        avg_loss = loss_sum / max(1, self.train_samples)  # 转成“平均loss”
        return correct, avg_loss, self.train_samples

    def get_next_train_batch(self):
        try:
            # Samples a new batch for personalizing
            (X, y) = next(self.iter_trainloader)
        except StopIteration:
            # restart the generator if the previous generator is exhausted.
            self.iter_trainloader = iter(self.trainloader)
            (X, y) = next(self.iter_trainloader)
        return (X, y)

    def get_next_test_batch(self):
        try:
            # Samples a new batch for personalizing
            (X, y) = next(self.iter_testloader)
        except StopIteration:
            # restart the generator if the previous generator is exhausted.
            self.iter_testloader = iter(self.testloader)
            (X, y) = next(self.iter_testloader)
        return (X, y)

    def save_model(self):
        model_path = os.path.join("models", self.dataset)
        if not os.path.exists(model_path):
            os.makedirs(model_path)
        torch.save(self.model, os.path.join(model_path, "user_" + self.id + ".pt"))

    def load_model(self):
        model_path = os.path.join("models", self.dataset)
        self.model = torch.load(os.path.join(model_path, "server" + ".pt"))

    @staticmethod
    def model_exists():
        return os.path.exists(os.path.join("models", "server" + ".pt"))
