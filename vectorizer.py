from torchvision import transforms as ts
from PIL import Image
from io import BytesIO
import torch
import torchvision.models as models


class ImageVectorizer:
    def __init__(self):
        self.normalize = ts.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        self.model = models.resnet50(weights='DEFAULT')
        self.model.fc = torch.nn.Linear(2048, 4096)

    def vectorize(self, image_data):
        image = Image.open(BytesIO(image_data)).convert("RGB")
        image = ts.Resize(256)(image)
        image = ts.CenterCrop(224)(image)
        tensor = ts.ToTensor()(image)
        tensor = self.normalize(tensor).reshape(1, 3, 224, 224)
        vector = self.model(tensor).cpu().detach().numpy().flatten()
        return vector
