import torch
import numpy as np
import cv2
from torchvision import transforms
from PIL import Image
import uuid

def generate_gradcam(model, image_file, target_class=None, save_dir="static/heatmaps/"):
    # ⬅️ مراحل Grad-CAM
    gradients = []
    activations = []

    def save_gradient(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    def save_activation(module, input, output):
        activations.append(output)

    # پردازش تصویر
    image = Image.open(image_file).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    tensor = transform(image).unsqueeze(0)

    # ثبت hook
    conv_layer = dict([*model.named_modules()])["features"]
    conv_layer.register_forward_hook(save_activation)
    conv_layer.register_full_backward_hook(save_gradient)

    # پیش‌بینی
    output = model(tensor)
    pred_class = output.argmax().item() if target_class is None else target_class

    model.zero_grad()
    score = output[0, pred_class]
    score.backward()

    pooled_grad = torch.mean(gradients[0], dim=[0, 2, 3])
    activation = activations[0].squeeze(0)

    for i in range(activation.shape[0]):
        activation[i, :, :] *= pooled_grad[i]

    heatmap = torch.mean(activation, dim=0).detach().numpy()
    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap)

    # ترکیب تصویر اصلی و heatmap
    img_cv = np.array(image.resize((224, 224)))
    heatmap = cv2.resize(heatmap, (224, 224))
    heatmap = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    superimposed = cv2.addWeighted(img_cv, 0.6, heatmap_color, 0.4, 0)

    # ذخیره
    filename = f"{uuid.uuid4().hex}.jpg"
    path = f"{save_dir}{filename}"
    cv2.imwrite(path, cv2.cvtColor(superimposed, cv2.COLOR_RGB2BGR))

    return filename
