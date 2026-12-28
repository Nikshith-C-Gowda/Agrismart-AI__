"""Local MobileNetV2 fallback when private Keras leaf weights are absent."""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import requests
from PIL import Image, ImageOps


# https://huggingface.co/onnx-community/mobilenet_v2_1.0_224-plant-disease-identification-ONNX
REVISION = "95110a1ffcc188d1b5a36524d52e303e40c2403d"
URL = ("https://huggingface.co/onnx-community/mobilenet_v2_1.0_224-plant-disease-identification-ONNX"
       f"/resolve/{REVISION}/onnx/model.onnx")
SHA256 = "c209f96f0a87a265b0ff6765c2e84d48038a7d8b8692d7629445b4513c344eb7"
CACHE = Path(__file__).resolve().parent / ".cache" / "plantvillage-mobilenet-v2.onnx"

# config.json id2label, in output order, using the app's crop___disease format.
LABELS = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy", "Cherry___Powdery_mildew", "Cherry___healthy",
    "Corn___Cercospora_leaf_spot_Gray_leaf_spot", "Corn___Common_rust",
    "Corn___Northern_leaf_blight", "Corn___healthy",
    "Grape___Black_rot", "Grape___Esca_(Black_Measles)", "Grape___Isariopsis_leaf_spot",
    "Grape___healthy", "Orange___Citrus_greening", "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper_bell___Bacterial_spot", "Pepper_bell___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Raspberry___healthy", "Soybean___healthy", "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites",
    "Tomato___Target_Spot", "Tomato___Yellow_Leaf_Curl_Virus", "Tomato___Mosaic_virus",
    "Tomato___healthy",
]


def model_path():
    if CACHE.is_file() and hashlib.sha256(CACHE.read_bytes()).hexdigest() == SHA256:
        return CACHE
    response = requests.get(URL, timeout=(5, 25))
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != SHA256:
        raise ValueError("Unexpected PlantVillage model checksum")
    CACHE.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=CACHE.parent, delete=False) as temp:
        temp.write(response.content)
    Path(temp.name).replace(CACHE)
    return CACHE


class PlantVillageModel:
    def __init__(self):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(model_path()), providers=["CPUExecutionProvider"])
        self.input_shape = self.session.get_inputs()[0].shape
        self.output_shape = self.session.get_outputs()[0].shape

    def predict_image(self, image):
        # preprocessor_config.json: resize shorter side to 256, center crop,
        # normalize RGB with mean/std 0.5, then convert NHWC to NCHW.
        image = ImageOps.fit(image.convert("RGB"), (256, 256), Image.Resampling.BILINEAR)
        pixels = np.asarray(image.crop((16, 16, 240, 240)), dtype=np.float32)
        batch = (pixels / 127.5 - 1).transpose(2, 0, 1)[None]
        logits = self.session.run(None, {self.session.get_inputs()[0].name: batch})[0][0]
        weights = np.exp(logits - logits.max())
        return weights / weights.sum()
