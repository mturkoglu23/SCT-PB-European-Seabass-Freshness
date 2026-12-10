from torch import nn
from torchvision.models import get_model, get_model_weights

NAMES = ['resnet18','resnet50','resnet101','mobilenet_v2','mobilenet_v3_large',
         'efficientnet_b0','efficientnet_b3','densenet121','convnext_tiny','vgg16']


def build_model(name, classes=4):
    if name not in NAMES:
        raise ValueError(f'Unsupported architecture: {name}')
    weights = get_model_weights(name).DEFAULT
    model = get_model(name, weights=weights)
    if hasattr(model, 'fc'):
        model.fc = nn.Linear(model.fc.in_features, classes)
        head = model.fc
    elif isinstance(model.classifier, nn.Linear):
        model.classifier = nn.Linear(model.classifier.in_features, classes)
        head = model.classifier
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, classes)
        head = model.classifier[-1]
    return model, head, str(weights)


def set_phase(model, head, head_only):
    for parameter in model.parameters():
        parameter.requires_grad = not head_only
    for parameter in head.parameters():
        parameter.requires_grad = True
    model.train()
    if head_only:
        # Keep frozen backbone batch statistics fixed too.
        model.eval()
        head.train()
