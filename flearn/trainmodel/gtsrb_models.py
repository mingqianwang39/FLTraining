# flearn/trainmodel/gtsrb_models.py
import torch.nn as nn
import torch.nn.functional as F

class MclrGTSRB(nn.Module):
    def __init__(self, num_classes: int = 43, in_chw=(3, 32, 32)):
        super().__init__()
        c, h, w = in_chw
        self.classifier = nn.Linear(c*h*w, num_classes, bias=True)
    def forward(self, x):
        x = self.classifier(x.view(x.size(0), -1))
        return F.log_softmax(x, dim=1)  # ★ 关键：对齐 NLLLoss


# 在gtsrb_models.py中替换CNNTraffic类
class CNNTraffic(nn.Module):
    def __init__(self, num_classes: int = 43):
        super().__init__()
        self.features = nn.Sequential(
            # 第一组 - 保持简单
            nn.Conv2d(3, 32, 5, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),  # 降低dropout

            # 第二组
            nn.Conv2d(32, 64, 5, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),  # 降低dropout

            # 第三组 - 简化
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2))  # 稍大一些的特征图
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),  # 降低dropout
            nn.Linear(128 * 4, num_classes)  # 简化分类器
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return F.log_softmax(x, dim=1)




# # 在gtsrb_models.py中替换CNNTraffic类
# class CNNTraffic(nn.Module):
#     def __init__(self, num_classes: int = 43):
#         super().__init__()
#         self.features = nn.Sequential(
#             # 第一组卷积
#             nn.Conv2d(3, 32, 3, padding=1),
#             nn.BatchNorm2d(32),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(32, 32, 3, padding=1),
#             nn.BatchNorm2d(32),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(2),
#             nn.Dropout2d(0.25),
#
#             # 第二组卷积
#             nn.Conv2d(32, 64, 3, padding=1),
#             nn.BatchNorm2d(64),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(64, 64, 3, padding=1),
#             nn.BatchNorm2d(64),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(2),
#             nn.Dropout2d(0.25),
#
#             # 第三组卷积
#             nn.Conv2d(64, 128, 3, padding=1),
#             nn.BatchNorm2d(128),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(128, 128, 3, padding=1),
#             nn.BatchNorm2d(128),
#             nn.ReLU(inplace=True),
#             nn.AdaptiveAvgPool2d((1, 1))
#         )
#
#         self.classifier = nn.Sequential(
#             nn.Dropout(0.5),
#             nn.Linear(128, 64),
#             nn.ReLU(inplace=True),
#             nn.Dropout(0.3),
#             nn.Linear(64, num_classes)
#         )
#
#     def forward(self, x):
#         x = self.features(x)
#         x = x.view(x.size(0), -1)
#         x = self.classifier(x)
#         return F.log_softmax(x, dim=1)




# class CNNTraffic(nn.Module):
#     def __init__(self, num_classes: int = 43):
#         super().__init__()
#         self.features = nn.Sequential(
#             nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
#             nn.MaxPool2d(2),
#             nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
#             nn.MaxPool2d(2),
#             nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
#             nn.AdaptiveAvgPool2d((1, 1))
#         )
#         self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, num_classes))
#     def forward(self, x):
#         x = self.features(x)
#         x = x.view(x.size(0), -1)
#         x = self.classifier(x)
#         return F.log_softmax(x, dim=1)  # ★ 关键：对齐 NLLLoss

