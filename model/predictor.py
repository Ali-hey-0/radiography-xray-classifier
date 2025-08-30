from torchvision import transforms
from PIL import Image
import json
import torch

# نگاشت index به اسم کلاس
with open("model/class_map.json", "r") as f:
    idx_to_class = json.load(f)


# ترنسفورم تصویر
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

def predict_image(image_file, model):
    image = Image.open(image_file).convert("RGB")
    tensor = transform(image).unsqueeze(0)
    output = model(tensor)
    probs = torch.nn.functional.softmax(output, dim=1)
    conf, pred = torch.max(probs, 1)
    return {
        "class_index": int(pred),
        "class_name": idx_to_class[str(int(pred))],
        "confidence": float(conf)
    }
