from flask import Flask, render_template, request
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from utils.treatment import get_treatment
import os

app = Flask(__name__)
model = load_model('../model/plant_model.h5')

classes = ['Early Blight','Late Blight','Leaf Mold','Septoria','Yellow Curl','Healthy']

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    img = cv2.imread(filepath)
    img = cv2.resize(img, (128,128))
    img = img / 255.0
    img = img.reshape(1,128,128,3)

    pred = model.predict(img)
    disease = classes[np.argmax(pred)]
    confidence = round(np.max(pred)*100,2)

    treatment = get_treatment(disease)

    return render_template('index.html',
                           prediction=disease,
                           confidence=confidence,
                           treatment=treatment,
                           image=filepath)

if __name__ == '__main__':
    app.run(debug=True)