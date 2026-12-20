import torch
import torch.nn as nn
import torchvision.models as models
import timm


class HybridDRModel(nn.Module):

    def __init__(self, num_classes=5):
        super().__init__()


        # =========================
        # ResNet50 Branch
        # =========================

        self.resnet = models.resnet50(
            weights=None
        )

        self.resnet.fc = nn.Identity()



        # =========================
        # DenseNet121 Branch
        # =========================

        self.densenet = models.densenet121(
            weights=None
        )

        self.densenet.classifier = nn.Identity()



        # =========================
        # EfficientNet-B0 Branch
        # =========================

        self.efficientnet = timm.create_model(
            "efficientnet_b0",
            pretrained=False,
            num_classes=0
        )



        # =========================
        # MobileNetV3 Branch
        # =========================

        self.mobilenet = models.mobilenet_v3_small(
            weights=None
        )

        self.mobilenet.classifier = nn.Identity()



        # Feature dimensions

        # ResNet50       = 2048
        # DenseNet121    = 1024
        # EfficientNet   = 1280
        # MobileNet      = 576


        total_features = (
            2048 +
            1024 +
            1280 +
            576
        )



        # =========================
        # Fusion Network
        # =========================

        self.fusion = nn.Sequential(

            nn.Linear(
                total_features,
                1024
            ),

            nn.ReLU(),

            nn.Dropout(0.4),


            nn.Linear(
                1024,
                256
            ),

            nn.ReLU(),

            nn.Dropout(0.3),


            nn.Linear(
                256,
                num_classes
            )

        )



    def forward(self, x):


        # Individual feature extraction

        res = self.resnet(x)

        dense = self.densenet(x)

        eff = self.efficientnet(x)

        mob = self.mobilenet(x)



        # Feature fusion

        features = torch.cat(
            [
                res,
                dense,
                eff,
                mob
            ],
            dim=1
        )



        # Final classification

        output = self.fusion(features)


        return output