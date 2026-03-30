import numpy as np
import pickle
from keras.models import load_model
from keras.preprocessing import image

MODEL_PATH = "backend/models/skin_model.h5"
CLASS_PATH = "backend/models/class_indices.pkl"

model = load_model(MODEL_PATH)

with open(CLASS_PATH, "rb") as f:
    class_indices = pickle.load(f)

labels = {v: k for k, v in class_indices.items()}

def predict(img_path):
    img = image.load_img(img_path, target_size=(224,224))
    img_array = image.img_to_array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)
    pred_class = labels[np.argmax(preds)]
    confidence = np.max(preds)

    return pred_class, float(confidence)