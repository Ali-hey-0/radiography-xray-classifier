import torch
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# مسیر مدل
model_path = "./covid_model.pth"

# کلاس‌ها
class_names = ["COVID", "Normal", "Viral Pneumonia", "Lung_Opacity"]

# بارگذاری مدل
model = models.densenet121(pretrained=True)
model.classifier = torch.nn.Linear(model.classifier.in_features, len(class_names))
model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

# دیتا تست (همون val/ که ساختی)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])
val_dataset = datasets.ImageFolder("./data/val", transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32)

# ارزیابی
correct = 0
total = 0

with torch.no_grad():
    for images, labels in val_loader:
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

accuracy = correct / total
print(f"✅ Accuracy on val set: {accuracy:.2%}")

from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in val_loader:
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# Classification report
print(classification_report(all_labels, all_preds, target_names=class_names))

# Confusion matrix
cm = confusion_matrix(all_labels, all_preds)
sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()
