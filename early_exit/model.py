"""AlexNet and BranchyAlexNet for 32 x 32 RGB crops."""

from torch import nn


FULL_DEPTH = (1.01, 1.01)
INPUT_SIZE = 32
CHANNELS = (3, 64, 192, 384, 256, 256)


def convolution(in_channels, out_channels):
    return (
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


def backbone_stage(start, stop):
    layers = []
    for index in range(start, stop):
        layers.extend(convolution(CHANNELS[index], CHANNELS[index + 1]))
        if index in (0, 1, 4):
            layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


def final_classifier(hidden, classes, pool=False):
    layers = [nn.AdaptiveAvgPool2d(4)] if pool else []
    layers.append(nn.Flatten(1))
    for width in (CHANNELS[-1] * 16, hidden):
        layers.extend((nn.Dropout(0.5), nn.Linear(width, hidden),
                       nn.BatchNorm1d(hidden), nn.ReLU(inplace=True)))
    layers.append(nn.Linear(hidden, classes))
    return nn.Sequential(*layers)


def intermediate_classifier(channels, classes):
    width = channels // 2
    return nn.Sequential(
        *convolution(channels, width),
        nn.AdaptiveAvgPool2d(4),
        nn.Flatten(1),
        nn.Linear(width * 16, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.5),
        nn.Linear(256, classes),
    )


class _AlexNetBackbone(nn.Module):
    def forward(self, images):
        return self.final_head(self.last(self.middle(self.first(images))))


class AlexNet(_AlexNetBackbone):
    branchy = False

    def __init__(self, num_classes=2):
        super().__init__()
        self.first = backbone_stage(0, 1)
        self.middle = backbone_stage(1, 4)
        self.last = backbone_stage(4, 5)
        self.final_head = final_classifier(4096, num_classes)


class BranchyAlexNet(_AlexNetBackbone):
    branchy = True

    def __init__(self, num_classes=2):
        super().__init__()
        self.first = backbone_stage(0, 1)
        self.first_head = intermediate_classifier(CHANNELS[1], num_classes)
        self.middle = backbone_stage(1, 4)
        self.middle_head = intermediate_classifier(CHANNELS[4], num_classes)
        self.last = backbone_stage(4, 5)
        self.final_head = final_classifier(1024, num_classes, pool=True)

        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                mode = "fan_out" if isinstance(layer, nn.Conv2d) else "fan_in"
                nn.init.kaiming_normal_(layer.weight, mode=mode, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def all_exits(self, images):
        first_features = self.first(images)
        middle_features = self.middle(first_features)
        return (
            self.first_head(first_features),
            self.middle_head(middle_features),
            self.final_head(self.last(middle_features)),
        )

    def route(self, image, thresholds):
        """Run only the stages needed to classify one crop."""
        if image.shape[0] != 1:
            raise ValueError("Routing expects one crop.")
        features = self.first(image)
        prediction = self.first_head(features)
        if prediction.softmax(dim=1).max().item() >= thresholds[0]:
            return prediction, 0

        features = self.middle(features)
        prediction = self.middle_head(features)
        if prediction.softmax(dim=1).max().item() >= thresholds[1]:
            return prediction, 1
        return self.final_head(self.last(features)), 2
