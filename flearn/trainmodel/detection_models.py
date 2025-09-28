# flearn/trainmodel/detection_models.py
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

def build_frcnn(num_classes: int, backbone: str = "resnet50", pretrained: bool = True):
    """
    构建 Faster R-CNN 检测模型，并替换分类头到 num_classes（含背景类）。
    """
    # weights 参数名在不同 torchvision 版本间略有差异，做兼容处理
    if backbone.lower() in ["resnet50", "r50", "res50"]:
        if hasattr(torchvision.models.detection, "fasterrcnn_resnet50_fpn_v2"):
            model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(
                weights="DEFAULT" if pretrained else None
            )
        else:
            model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
                pretrained=pretrained
            )
    elif backbone.lower() in ["mobilenet", "mbv3", "mobilenetv3"]:
        model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
            weights="DEFAULT" if pretrained else None
        )
    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model
