import torch
import torch.nn as nn
from torchvision import models


class POLCOVIDCNN(nn.Module):

    def __init__(self, num_classes=2):

        super().__init__()

        self.backbone = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )

        original_conv = self.backbone.conv1

        self.backbone.conv1 = nn.Conv2d(
            1,
            original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=False
        )

        with torch.no_grad():
            self.backbone.conv1.weight[:] = (
                original_conv.weight.mean(dim=1, keepdim=True)
            )

        num_features = self.backbone.fc.in_features

        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(
                num_features,
                num_classes
            )
        )

    def forward(self, image):

        return self.backbone(image)