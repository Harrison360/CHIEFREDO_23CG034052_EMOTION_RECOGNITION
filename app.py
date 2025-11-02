from flask import Flask, render_template, request
from deepface import DeepFace
import os

app = Flask(__name__)

MODEL_PATH = "face_emotionModel.h5"
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze_emotion():
    if 'file' not in request.files:
        return "No file uploaded", 400

    file = request.files['file']
    if file.filename == '':
        return "No file selected", 400

    # Save uploaded image
    img_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(img_path)

    # Run emotion analysis
    result = DeepFace.analyze(img_path=img_path, actions=['emotion'], enforce_detection=False)

    # DeepFace sometimes returns a list
    if isinstance(result, list):
        result = result[0]

    dominant = result.get("dominant_emotion", "Unknown")

    return render_template('result.html', emotion=dominant, image_path=img_path)

if __name__ == '__main__':
    app.run(debug=True)
