
import torch
import numpy as np
import cv2

from model import transform, DEVICE

def generate_gradcam(model, image, target_class=None):

    activations = None
    gradients = None

    target_layer = model.features[12]

    def forward_hook(module, input, output):
        nonlocal activations
        activations = output

    def backward_hook(module, grad_input, grad_output):
        nonlocal gradients
        gradients = grad_output[0]

    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        input_tensor = transform(image).unsqueeze(0).to(DEVICE)
        input_tensor.requires_grad_(True)

        model.zero_grad()
        outputs = model(input_tensor)

        if target_class is None:
            target_class = outputs.argmax(dim=1).item()

        score = outputs[0, target_class]
        score.backward()

        weights = gradients.mean(dim=(2, 3), keepdim=True)

        cam = (weights * activations).sum(dim=1)
        cam = torch.relu(cam)

        cam = cam.squeeze().detach().cpu().numpy()

        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        original = np.array(image.convert("RGB"))
        height, width = original.shape[:2]

        cam = cv2.resize(cam, (width, height))
        heatmap = np.uint8(255 * cam)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)

        return overlay

    finally:
        forward_handle.remove()
        backward_handle.remove()
