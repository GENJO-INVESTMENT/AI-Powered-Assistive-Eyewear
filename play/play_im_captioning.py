from transformers import AutoProcessor, AutoModelForImageTextToText
from system_configs.settings import reader_settings as rs

models_dir = rs.get('image_captioning_model_dir')
processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-large", cache_dir=models_dir)
model = AutoModelForImageTextToText.from_pretrained("Salesforce/blip-image-captioning-large", cache_dir=models_dir)

from PIL import Image

image_path = "data/test_10.jpg"
image = Image.open(image_path).convert("RGB")

# conditional image captioning
text = "a photo of"
inputs = processor(images=image, text=text, return_tensors="pt")

outputs = model.generate(**inputs)
print(processor.decode(outputs[0], skip_special_tokens=True))

# unconditional image captioning
inputs = processor(images=image, return_tensors="pt")

outputs = model.generate(**inputs)
print(processor.decode(outputs[0], skip_special_tokens=True))
