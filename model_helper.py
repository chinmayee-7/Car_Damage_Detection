from PIL import Image
import torch
from torchvision import transforms, models
from torch import nn

trained_model = None
class_names = [
    'Front Breakage',
    'Front Crushed',
    'Front Normal',
    'Rear Breakage',
    'Rear Crushed',
    'Rear Normal'
]

# Resnet model
class CarClassifierResnet(nn.Module):
    def __init__(self, num_classes = 6):
        super().__init__()
        self.model = models.resnet50(weights = 'DEFAULT')

        ## Freeze all parameters except the 4th layer --> which is the final fc layer
        for param in self.model.parameters():
            param.requires_grad = False

        for param in self.model.layer4.parameters():
            param.requires_grad = True

        self.model.fc = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(self.model.fc.in_features, num_classes)
        )

    def forward(self, x):
        x = self.model(x)
        return x

def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean = [0.485, 0.456, 0.406],
            std = [0.229, 0.224, 0.225]
        )
    ])
    image = transform(image).unsqueeze(0)
    # initially (32, 3, 224, 224), but after applying unsqueeze --> (1, 3, 224, 224)
    global trained_model

    if trained_model is None:
        trained_model = CarClassifierResnet()
        trained_model.load_state_dict(
            torch.load("model/saved_model.pth", map_location = torch.device('cpu'))
        )
        trained_model.eval()

    with torch.no_grad():
        output = trained_model(image)
        _, predicted_class = torch.max(output, 1)
        return class_names[predicted_class.item()]

