"""Two-branch ResNet-18 with late fusion."""
import torch
import torch.nn as nn
import torchvision


def resnet18_branch(in_ch, pretrained=True):
    """ImageNet ResNet-18 feature extractor with an in_ch-channel first conv."""
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.resnet18(weights=weights)
    old = m.conv1.weight.data
    new = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
    with torch.no_grad():
        avg = old.mean(dim=1, keepdim=True)
        if in_ch == 4:
            new.weight[:, :3] = old
            new.weight[:, 3:] = avg
        else:
            new.weight[:] = avg.repeat(1, in_ch, 1, 1)
    m.conv1 = new
    m.fc = nn.Identity()
    return m


class TwoBranchNet(nn.Module):
    """modality: both | optical | sar."""

    def __init__(self, modality='both', pretrained=True, dropout=0.3, n_classes=3):
        super().__init__()
        self.modality = modality
        dim = 0
        if modality in ('both', 'optical'):
            self.opt_branch = resnet18_branch(4, pretrained)
            dim += 512
        if modality in ('both', 'sar'):
            self.sar_branch = resnet18_branch(2, pretrained)
            dim += 512
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, n_classes))

    def forward(self, x_opt, x_sar):
        feats = []
        if self.modality in ('both', 'optical'):
            feats.append(self.opt_branch(x_opt))     # (B, 512)
        if self.modality in ('both', 'sar'):
            feats.append(self.sar_branch(x_sar))     # (B, 512)
        return self.head(torch.cat(feats, dim=1))   # logits


def count_params(model):
    return sum(p.numel() for p in model.parameters())
