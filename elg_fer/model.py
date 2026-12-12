import timm
import torch
from torch import nn
from torch.nn import functional as F

CLASSES = ("anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral")
SIZE = 128
BACKBONE = "mobilenetv4_hybrid_medium.ix_e550_r256_in1k"
ABLATIONS = ("full", "backbone", "no-local", "no-global", "no-mix", "no-gate",
             "no-distillation", "cross-entropy")


def depthwise(width):
    return nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False)


class GlobalAssociation(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.position = depthwise(width)

    def forward(self, x):
        pooled = F.avg_pool2d(x, 2)
        tokens = (pooled + self.position(pooled)).flatten(2).transpose(1, 2)
        tokens = self.norm(tokens)
        associated, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        spatial = associated.transpose(1, 2).reshape_as(pooled)
        return F.interpolate(spatial, size=x.shape[-2:], mode="nearest")


class AttentionConvMix(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = depthwise(width)
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(width, width // 4, 1),
            nn.SiLU(), nn.Conv2d(width // 4, width, 1), nn.Sigmoid()
        )
        self.mix = nn.Parameter(torch.zeros(1, width, 1, 1))

    def forward(self, x):
        blend = self.mix.sigmoid()
        return x + blend * self.conv(x) + (1 - blend) * self.attention(x) * x


class ELGFER(nn.Module):
    def __init__(self, variant, pretrained):
        super().__init__()
        self.variant = variant
        self.backbone = timm.create_model(BACKBONE, pretrained=pretrained,
                                          features_only=True, out_indices=(3, 4))
        local_channels, global_channels = self.backbone.feature_info.channels()
        width = 96
        self.global_projection = nn.Conv2d(global_channels, width, 1)
        if variant != "backbone":
            self.local_projection = nn.Conv2d(local_channels, width, 1)
            if variant != "no-local":
                self.local = nn.Sequential(depthwise(width), nn.BatchNorm2d(width),
                                           nn.SiLU(), nn.Conv2d(width, width, 1))
            if variant != "no-global":
                self.associate = GlobalAssociation(width)
            if variant != "no-gate":
                self.gate = nn.Conv2d(width * 2, width, 1)
            if variant != "no-mix":
                self.mix = AttentionConvMix(width)
        self.classifier = nn.Linear(width, len(CLASSES))

    def forward(self, image):
        detail, context = self.backbone(image)
        context = self.global_projection(context)
        if self.variant == "backbone":
            return self.classifier(context.mean(dim=(2, 3)))
        detail = self.local_projection(detail)
        if self.variant != "no-local":
            detail = detail + self.local(detail)
        if self.variant != "no-global":
            context = context + self.associate(context)
        context = F.interpolate(context, size=detail.shape[-2:], mode="nearest")
        if self.variant == "no-gate":
            fused = (detail + context) * 0.5
        else:
            weight = self.gate(torch.cat((detail, context), dim=1)).sigmoid()
            fused = weight * detail + (1 - weight) * context
        if self.variant != "no-mix":
            fused = self.mix(fused)
        return self.classifier(fused.mean(dim=(2, 3)))


def build(variant="full", pretrained=False):
    if variant == "teacher":
        return timm.create_model("resnet50", pretrained=pretrained, num_classes=len(CLASSES))
    if variant not in ABLATIONS:
        raise ValueError(f"Unknown model variant: {variant}")
    return ELGFER(variant, pretrained)


def load_model(path, device="cpu", expected_variant=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["classes"] != list(CLASSES) or checkpoint["size"] != SIZE:
        raise ValueError("Checkpoint has incompatible classes or input size")
    if expected_variant is not None and checkpoint["variant"] != expected_variant:
        raise ValueError(f"Checkpoint variant must be {expected_variant}")
    model = build(checkpoint["variant"])
    model.load_state_dict(checkpoint["model"])
    model.inference_policy = checkpoint.get("inference_policy", {"temperature": 1.0, "threshold": 0.6})
    return model.to(device).eval()
