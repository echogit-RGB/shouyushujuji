"""CNN 模型定义（任务书「深度学习方法」实现）。

提供三种可切换的卷积神经网络实现，均满足任务书
「自行设计网络结构，或使用 ResNet、MobileNet 等经典架构进行迁移学习」：

  simple_cnn : 自行设计的轻量 CNN（3 个卷积块 + 全局池化 + 全连接）
  mobilenet  : MobileNetV3-Small，ImageNet 预训练权重迁移学习（默认）
  resnet18   : ResNet-18，ImageNet 预训练权重迁移学习
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

ARCHS = ("mobilenet", "simple_cnn", "resnet18")


class SimpleCNN(nn.Module):
    """自行设计的轻量 CNN：用于与迁移学习模型做结构/参数量对照。"""

    def __init__(self, num_classes: int):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def build_model(num_classes: int, pretrained: bool = True, arch: str = "mobilenet"):
    """按架构名构建模型；pretrained=False 用于加载自训练权重时的推理。"""
    if arch not in ARCHS:
        raise ValueError("未知架构 %s，可选 %s" % (arch, ARCHS))
    if arch == "simple_cnn":
        return SimpleCNN(num_classes)
    if arch == "resnet18":
        w = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet18(weights=w)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        return net
    w = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.mobilenet_v3_small(weights=w)
    net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, num_classes)
    return net


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def normalize_transform():
    """供推理端复用：与 dataset.py 的 val/test 变换保持一致。"""
    from torchvision import transforms
    from config import IMG_SIZE
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
