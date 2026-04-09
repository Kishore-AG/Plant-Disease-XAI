import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_planes, in_planes // ratio, bias=False),
            nn.ReLU(),
            nn.Linear(in_planes // ratio, in_planes, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x).view(x.size(0), -1))
        max_out = self.fc(self.max_pool(x).view(x.size(0), -1))
        return self.sigmoid(avg_out + max_out).view(x.size(0), x.size(1), 1, 1)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv1   = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv1(x))


class PlantModel(nn.Module):
    def __init__(self, num_classes, model_name="b2", pretrained=True, dropout=0.4):
        super().__init__()

        if model_name == "b0":
            backbone     = models.efficientnet_b0(weights='DEFAULT' if pretrained else None)
            out_channels = 1280
        elif model_name == "b2":
            backbone     = models.efficientnet_b2(weights='DEFAULT' if pretrained else None)
            out_channels = 1408
        elif model_name == "b3":
            backbone     = models.efficientnet_b3(weights='DEFAULT' if pretrained else None)
            out_channels = 1536
        else:
            raise ValueError("Unsupported model_name. Choose 'b0', 'b2', or 'b3'.")

        self.features = backbone.features
        self.ca       = ChannelAttention(out_channels)
        self.sa       = SpatialAttention()
        self.pool     = nn.AdaptiveAvgPool2d(1)
        self.flatten  = nn.Flatten()

        # Dropout kept active even at inference for MC Dropout uncertainty estimation.
        # p is read from config['model']['dropout'] and passed in by the caller.
        self.head = nn.Sequential(
            nn.Linear(out_channels, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(p=dropout),
        )

        self.classifier    = nn.Linear(512, num_classes)
        self.evidence_head = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.ca(x) * x
        x = self.sa(x) * x
        x = self.pool(x)
        x = self.flatten(x)
        x = self.head(x)

        logits   = self.classifier(x)
        evidence = F.softplus(self.evidence_head(x))
        return logits, evidence

    def enable_dropout(self):
        """Call before MC Dropout inference to force Dropout layers active."""
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train()