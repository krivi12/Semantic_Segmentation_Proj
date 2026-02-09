from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
import torch

model_name = "nvidia/segformer-b0-finetuned-ade-512-512"  # small, M4-friendly

processor = SegformerImageProcessor.from_pretrained(model_name)
model = SegformerForSemanticSegmentation.from_pretrained(model_name)

device = torch.device("mps")
model.to(device)

dummy_input = torch.randn(1, 3, 512, 512, device=device)
with torch.no_grad():
    outputs = model(pixel_values=dummy_input)

print("Logits shape:", outputs.logits.shape)