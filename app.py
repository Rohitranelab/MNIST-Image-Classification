from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import base64
import io

app = Flask(__name__)

model = load_model('model/mnist.h5')

def predict_digit(image):
    image = image.convert("L")
    image = np.array(image)

    # Invert image
    # Canvas: white background + black digit
    # MNIST: black background + white digit
    image = 255 - image
    coords = np.argwhere(image > 30)

    if coords.size == 0:
        return 0, 0.0

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    cropped = image[y_min:y_max + 1, x_min:x_max + 1]
    height, width = cropped.shape
    size = max(height, width)
    square = np.zeros((size, size), dtype=np.uint8)

    y_offset = (size - height) // 2
    x_offset = (size - width) // 2

    square[y_offset:y_offset + height, x_offset:x_offset + width] = cropped

    # Resize to MNIST size
    image = Image.fromarray(square)
    image = image.resize((28, 28), Image.Resampling.LANCZOS)
    image = np.array(image)
    image = image.astype("float32") / 255.0
    image = image.reshape(1, 28, 28, 1)
    prediction = model.predict(image, verbose=0)[0]
    digit = int(np.argmax(prediction))
    confidence = float(np.max(prediction))

    return digit, confidence

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods = ['POST'])
def predict():
    try:
        data = request.get_json()

        if not data or "image" not in data:
             return jsonify({
                  "error" : "No Image received",
             }), 400

        image_data = data['image']

        if "," in image_data:
             image_data = image_data.split(",", 1)[1]

        image_data = image_data.strip()
        image_data += "=" * (-len(image_data) % 4)
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        digit, confidence = predict_digit(image)

        return jsonify({
            'digit' : digit,
            'confidence' : round(confidence * 100, 2)
        })

    except Exception as e:
                return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":
    app.run(debug=True)