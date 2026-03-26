import numpy as np
import cv2
from tensorflow.keras.models import load_model

model = load_model('plant_model.h5')

classes = ['Early Blight','Late Blight','Leaf Mold','Septoria','Yellow Curl','Healthy']

def predict_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (128,128))
    img = img / 255.0
    img = img.reshape(1,128,128,3)

    pred = model.predict(img)
    return classes[np.argmax(pred)], np.max(pred)