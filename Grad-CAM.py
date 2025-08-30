import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from torchvision.models.densenet import DenseNet
from PIL import Image
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ✅ مدل DenseNet با اصلاح inplace
class DenseNetNoInplace(DenseNet):
    def forward(self, x):
        features = self.features(x)
        out = torch.nn.functional.relu(features, inplace=False)  # ⛔ حذف inplace
        out = torch.nn.functional.adaptive_avg_pool2d(out, (1, 1))
        out = torch.flatten(out, 1)
        out = self.classifier(out)
        return out

# 🧠 ساخت مدل
model = DenseNetNoInplace(
    growth_rate=32, block_config=(6, 12, 24, 16),
    num_init_features=64, bn_size=4, drop_rate=0,
    num_classes=4  # چون ما 4 کلاس داریم
)

# 📦 لود وزن‌های آموزش‌داده‌شده
model.load_state_dict(torch.load("./covid_model.pth", map_location="cpu"))
model.eval()

# 📐 تبدیل تصویر
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# 🖼️ مسیر عکس
image_path = "./data/val/COVID/COVID-1019.png"
image = Image.open(image_path).convert("RGB")
image_tensor = transform(image).unsqueeze(0)

# 🔍 Grad-CAM
final_conv_layer = "features"

def get_gradcam(model, image_tensor, target_class=None):
    gradients = []
    activations = []

    def save_gradients(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    def save_activations(module, input, output):
        activations.append(output)

    # ثبت hook روی لایه مورد نظر
    conv_layer = dict([*model.named_modules()])[final_conv_layer]
    conv_layer.register_forward_hook(save_activations)
    conv_layer.register_full_backward_hook(save_gradients)

    # پیش‌بینی
    output = model(image_tensor)
    if target_class is None:
        target_class = output.argmax().item()

    # بک‌پراپاگیشن برای کلاس هدف
    model.zero_grad()
    class_score = output[0, target_class]
    class_score.backward()

    # محاسبه Grad-CAM
    pooled_gradients = torch.mean(gradients[0], dim=[0, 2, 3])
    activations = activations[0].squeeze(0)
    for i in range(activations.shape[0]):
        activations[i, :, :] *= pooled_gradients[i]

    heatmap = torch.mean(activations, dim=0).detach().numpy()
    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap)
    return heatmap, target_class

# 🎯 اجرای Grad-CAM
heatmap, pred_class = get_gradcam(model, image_tensor)

# 📸 بارگذاری و ترکیب تصویر اصلی با heatmap
img_cv = cv2.imread(image_path)
img_cv = cv2.resize(img_cv, (224, 224))
heatmap = cv2.resize(heatmap, (224, 224))
heatmap = np.uint8(255 * heatmap)
heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
superimposed_img = cv2.addWeighted(img_cv, 0.6, heatmap_color, 0.4, 0)

# 🔍 نمایش تصویر
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.title("Original Image")
plt.imshow(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title(f"Grad-CAM (Pred class: {pred_class})")
plt.imshow(cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB))
plt.axis('off')

plt.tight_layout()
plt.show()
