from flask import Flask, request, jsonify
from flask_cors import CORS
import os
from prediction.predict import predict

app = Flask(__name__)
CORS(app)

# Upload folder
UPLOAD_FOLDER = "backend/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/")
def home():
    return "Skin Disease AI Backend Running ✅"

@app.route("/predict", methods=["POST"])
def predict_api():
    try:
        # Check file
        if 'file' not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files['file']

        if file.filename == "":
            return jsonify({"error": "Empty filename"}), 400

        # Save file
        path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(path)

        # Predict
        result, confidence = predict(path)

        # Delete file after prediction
        os.remove(path)

        return jsonify({
            "disease": result,
            "confidence": round(confidence * 100, 2)
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":
    app.run(debug=True)