!pip install -q transformers torch pillow
from transformers import CLIPProcessor, CLIPModel
import torch
from PIL import Image
from google.colab import files
model_name="openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(model_name)
processor=CLIPProcessor.from_pretrained(model_name)
print("CLIP model loaded successfully")
uploaded=files.upload()
image_path=list(uploaded.keys())[0]
image=Image.open(image_path).convert("RGB")
image
labels=[
    "a cat",
    "a dog",
    "a horse"
]
inputs = processor(text=labels, images=image, return_tensors="pt", padding=True)
with torch.no_grad():
  outputs = model(**inputs)
  logits_per_image = outputs.logits_per_image
  probs = logits_per_image.softmax(dim=1)
  print("Prediction Probabilities:\n")

for label, prob in zip(labels, probs[0]):
  print(f"{label}: {prob.item()*100:.2f}%")
  from transformers import BlipProcessor,BlipForConditionalGeneration
import torch
from PIL import Image
from google.colab import files
model_name ="Salesforce/blip-image-captioning-base"
processor = BlipProcessor.from_pretrained(model_name)
model = BlipForConditionalGeneration.from_pretrained(model_name)
print("BLIP model loaded successfully")
uploaded=files.upload()
image_path=list(uploaded.keys())[0]
image=Image.open(image_path).convert("RGB")
image
inputs = processor(image return_tensors="pt")
with torch.no_grad():
  outputs = model.generate(**inputs)
caption=processor.decode(output[0],skip_special_tokens=True)
print("Generated Caption:\n")
print(caption)
