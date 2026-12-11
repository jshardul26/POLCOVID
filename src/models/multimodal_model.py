# src/models/multimodal_model.py

import torch
import torch.nn as nn
import torchvision.models as models


class POLCOVIDMultimodalModel(nn.Module):

    def __init__(self, metadata_dim, num_classes=2):
        super().__init__()

        backbone = models.resnet18(weights="DEFAULT")

        original_conv = backbone.conv1

        backbone.conv1 = nn.Conv2d(
            1,
            original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=False
        )

        with torch.no_grad():
            backbone.conv1.weight[:] = (
                original_conv.weight.sum(dim=1, keepdim=True)
            )

        image_features = backbone.fc.in_features
        backbone.fc = nn.Identity()

        self.image_encoder = backbone

        self.metadata_encoder = nn.Sequential(
            nn.Linear(metadata_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Linear(image_features + 32, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, image, metadata):

        image_features = self.image_encoder(image)

        metadata_features = self.metadata_encoder(metadata)

        combined = torch.cat(
            [image_features, metadata_features],
            dim=1
        )

        output = self.classifier(combined)

        return output