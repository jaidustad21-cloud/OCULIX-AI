import torch
import cv2
import numpy as np
from PIL import Image

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer

        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self.forward_hook)
        target_layer.register_full_backward_hook(self.backward_hook)


    def forward_hook(self, module, input, output):
        self.activations = output


    def backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]


    def generate(self, image, class_idx):

        self.model.zero_grad()

        output = self.model(image)

        score = output[:, class_idx]

        score.backward()


        gradients = self.gradients[0]
        activations = self.activations[0]


        weights = torch.mean(
            gradients,
            dim=(1,2)
        )


        cam = torch.zeros(
            activations.shape[1:],
            device=activations.device
        )


        for i,w in enumerate(weights):
            cam += w * activations[i]


        cam = torch.relu(cam)

        cam = cam.detach().cpu().numpy()


        cam = cv2.resize(
            cam,
            (224,224)
        )


        cam = cam - np.min(cam)
        cam = cam / np.max(cam)


        return cam



def create_heatmap(original_path, cam, output_path):

    image = cv2.imread(original_path)

    image = cv2.resize(
        image,
        (224,224)
    )


    heatmap = cv2.applyColorMap(
        np.uint8(255*cam),
        cv2.COLORMAP_JET
    )


    overlay = heatmap*0.4 + image*0.6


    cv2.imwrite(
        output_path,
        overlay
    )