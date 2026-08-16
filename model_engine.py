import io
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions,
)


class ImageClassifier:

  def __init__(self):
    print("Loading pre-trained MobileNetV2 model...")
    # Load MobileNetV2 with ImageNet weights
    self.model = MobileNetV2(weights="imagenet")
    print("MobileNetV2 loaded successfully.")

  def predict(self, image_bytes, top_k=5):
    # Load and convert image to RGB
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224))

    # Convert to numpy array and preprocess
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # Perform inference
    preds = self.model.predict(img_array, verbose=0)
    decoded = decode_predictions(preds, top=top_k)[0]

    results = []
    for _, label, prob in decoded:
      results.append({
          "label": label.replace("_", " ").title(),
          "confidence": round(float(prob) * 100, 2),
      })
    return results