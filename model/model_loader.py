import torch
from torchvision.models.densenet import DenseNet

class DenseNetNoInplace(DenseNet):
    def forward(self, x):
        features = self.features(x)
        out = torch.nn.functional.relu(features, inplace=False)
        out = torch.nn.functional.adaptive_avg_pool2d(out, (1, 1))
        out = torch.flatten(out, 1)
        out = self.classifier(out)
        return out

def load_model(path="covid_model.pth"):
    model = DenseNetNoInplace(
        growth_rate=32, block_config=(6, 12, 24, 16),
        num_init_features=64, bn_size=4, drop_rate=0,
        num_classes=4
    )
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model
