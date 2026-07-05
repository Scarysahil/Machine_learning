import torch
import torch.nn as nn
from src.features import get_adapted_resnet50

# Gradient Reversal Layer (GRL) for domain adaptation
class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        # We negate the gradient and multiply by adversarial weight alpha
        return grad_output.neg() * ctx.alpha, None

class GradientReversalLayer(nn.Module):
    def __init__(self, alpha=1.0):
        super(GradientReversalLayer, self).__init__()
        self.alpha = alpha

    def forward(self, x):
        return GradientReversal.apply(x, self.alpha)


class StandardResNet50(nn.Module):
    """
    Standard 6-channel adapted ResNet50 classifier.
    """
    def __init__(self, num_classes=30, pretrained=True):
        super(StandardResNet50, self).__init__()
        self.feature_extractor = get_adapted_resnet50(pretrained=pretrained)
        self.fc = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        features = self.feature_extractor(x)
        features = features.view(features.size(0), -1)
        return self.fc(features)


class DANNResNet50(nn.Module):
    """
    Domain-Adversarial ResNet50 for batch effect robustness.
    Includes GRL and a domain classifier to make features batch-invariant.
    """
    def __init__(self, num_classes=30, num_domains=7, pretrained=True):
        super(DANNResNet50, self).__init__()
        self.feature_extractor = get_adapted_resnet50(pretrained=pretrained)
        
        # siRNA classification head
        self.class_classifier = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
        
        # Batch (domain) classification head
        self.domain_classifier = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_domains)
        )

    def forward(self, x, alpha=1.0):
        features = self.feature_extractor(x)
        features = features.view(features.size(0), -1)
        
        # Class predictions
        class_preds = self.class_classifier(features)
        
        # Domain predictions with gradient reversal
        reverse_features = GradientReversal.apply(features, alpha)
        domain_preds = self.domain_classifier(reverse_features)
        
        return class_preds, domain_preds
