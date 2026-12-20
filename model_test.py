import torch
from models.hybrid_model import HybridDRModel


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)


model = HybridDRModel(num_classes=5)

model = model.to(device)


dummy_image = torch.randn(1, 3, 224, 224).to(device)


with torch.no_grad():
    output = model(dummy_image)


print("Output shape:", output.shape)

print("Test completed successfully")