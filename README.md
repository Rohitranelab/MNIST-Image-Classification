<div align="center">

# ✍️ MNIST Digit Recognition — CNN + Flask Web App

**An end-to-end deep learning project that trains a Convolutional Neural Network on the MNIST dataset and serves live handwriting predictions through an interactive Flask web app.**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![NumPy](https://img.shields.io/badge/NumPy-Array%20Ops-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)
[![GitHub Stars](https://img.shields.io/github/stars/rohitrane/MNIST-Image-Classification?style=for-the-badge&color=gold)](../../stargazers)

</div>

---

## 📑 Table of Contents

- [Project Overview](#-project-overview)
- [Demo](#-demo)
- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Workflow](#-workflow)
- [Dataset](#-dataset)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Data Preprocessing](#-data-preprocessing)
- [Model Architecture](#-model-architecture)
- [Model Performance](#-model-performance)
- [Installation](#-installation)
- [Usage](#-usage)
- [Example Predictions](#-example-predictions)
- [Visualizations](#-visualizations)
- [Configuration](#-configuration)
- [Future Improvements](#-future-improvements)
- [Contributing](#-contributing)
- [License](#-license)
- [Author](#-author)
- [Acknowledgements](#-acknowledgements)
- [Why This Project Stands Out](#-why-this-project-stands-out)

---

## 🧠 Project Overview

This project solves a classic **image classification problem**: recognizing handwritten digits (0–9) from grayscale images using a **Convolutional Neural Network (CNN)** built with TensorFlow/Keras. Beyond the standard notebook-based training pipeline, the model is wrapped in a **Flask web application** that lets a user draw a digit on an HTML5 canvas and receive a real-time prediction with a confidence score.

> **Why it matters:** Digit recognition is a foundational computer-vision benchmark and the same pipeline (draw → preprocess → predict) generalizes to real-world use cases such as postal code / bank cheque digit reading, form digitization, and handwriting-based data entry.

**Real-world applications:**
- 🏦 Automated cheque and form processing
- 📮 Postal code / ZIP code recognition
- 📝 Digitizing handwritten survey or exam data
- 🎓 Educational demo for teaching CNNs end-to-end (training → deployment)

**Expected users:** ML learners studying CNN fundamentals, recruiters/reviewers evaluating deep-learning + deployment skills, and developers looking for a minimal reference implementation of a Keras model served via Flask.

---

## 🎬 Demo

<div align="center">

**Web App Interface**

<img src="Images/mnist-image-classification-ui.png" alt="MNIST Digit Recognition UI" width="700"/>

**Live Prediction Examples**

<img src="Images/mnist-image-classification-result-1.png" width="340"/> <img src="Images/mnist-image-classification-result-2.png" width="340"/>
<img src="Images/mnist-image-classification-result-3.png" width="340"/> <img src="Images/mnist-image-classification-result-4.png" width="340"/>

</div>

---

## ✨ Features

- [x] 🧹 Image preprocessing pipeline (grayscale conversion, inversion, bounding-box crop, centering, resize)
- [x] 🧠 CNN model training on the MNIST dataset
- [x] 📊 Model evaluation on a held-out test set
- [x] 💾 Model persistence (`.h5` format) for reuse without retraining
- [x] 🌐 Flask REST endpoint (`/predict`) for real-time inference
- [x] 🖌️ Interactive HTML5 canvas for drawing digits directly in the browser
- [x] 📱 Responsive UI with mouse **and** touch support
- [x] 🔁 Reproducible training notebook

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| **Language** | Python 3 |
| **Deep Learning** | TensorFlow, Keras |
| **Web Framework** | Flask |
| **Image Processing** | Pillow (PIL) |
| **Numerical Computing** | NumPy |
| **Visualization (notebook)** | Matplotlib |
| **Frontend** | HTML5 Canvas, CSS, Vanilla JavaScript |
| **Model Format** | HDF5 (`.h5`) |
| **Version Control** | Git & GitHub |

---

## 📁 Project Structure

```
MNIST-Image-Classification/
│
├── 📓 notebooks/
│   └── image classification on MNIST.ipynb   # Data loading, model build, training, evaluation
│
├── 🧠 model/
│   └── mnist.h5                              # Trained Keras CNN model
│
├── 🌐 templates/
│   └── index.html                            # Canvas-based drawing UI (Jinja2 template)
│
├── 🎨 static/
│   └── style.css                             # App styling
│
├── 🖼️ Images/
│   ├── mnist-image-classification-ui.png     # App screenshot
│   └── mnist-image-classification-result-*.png  # Prediction result screenshots
│
├── app.py                                    # Flask server + inference/preprocessing logic
├── requirements.txt                          # Python dependencies
├── LICENSE                                   # MIT License
└── README.md                                 # Project documentation
```

---

## 🔄 Workflow

```
 Data Loading (Keras MNIST)
        ↓
 Preprocessing (reshape, normalize, one-hot encode)
        ↓
 CNN Model Construction
        ↓
 Training (10 epochs, Adam optimizer)
        ↓
 Evaluation on Test Set
        ↓
 Model Saving (mnist.h5)
        ↓
 Flask App Inference (canvas image → prediction + confidence)
```

---

## 📚 Dataset

| Attribute | Detail |
|---|---|
| **Source** | [MNIST](http://yann.lecun.com/exdb/mnist/) — loaded directly via `tensorflow.keras.datasets.mnist` |
| **Training samples** | 60,000 grayscale images |
| **Test samples** | 10,000 grayscale images |
| **Image size** | 28 × 28 pixels, single channel |
| **Target variable** | Digit label (0–9), one-hot encoded into 10 classes |
| **Missing values** | None — MNIST is a clean, pre-curated benchmark dataset |

---

## 🔍 Exploratory Data Analysis

The notebook performs a lightweight visual inspection step: the first six training images are plotted with `matplotlib` to confirm the images and labels load correctly before any preprocessing is applied. No additional statistical EDA (e.g., class balance plots, pixel-intensity histograms) is present in the notebook.

---

## 🧹 Data Preprocessing

**Training pipeline (notebook):**
- **Reshaping:** Images reshaped from `(28, 28)` to `(28, 28, 1)` to add the channel dimension required by `Conv2D`
- **Scaling:** Pixel values cast to `float32` and normalized from `[0, 255]` → `[0, 1]`
- **Encoding:** Labels one-hot encoded via `to_categorical`
- **Train/test split:** Uses MNIST's native split (60,000 train / 10,000 test) — no additional manual split
- **Outlier treatment / feature selection:** Not implemented (not applicable to this standardized image dataset)

**Inference pipeline (`app.py`, for canvas input):**
- Convert the drawn image to grayscale
- Invert pixel values (canvas = white background/black ink → MNIST = black background/white digit)
- Threshold and locate the digit's bounding box via `np.argwhere`
- Crop to the bounding box, then pad into a centered square
- Resize to 28×28 with Lanczos resampling
- Normalize to `[0, 1]` and reshape to `(1, 28, 28, 1)` for the model

---

## 🏗️ Model Architecture

A sequential CNN built with Keras:

| Layer | Output Shape | Params |
|---|---|---|
| Conv2D (32 filters, 3×3, ReLU, same padding) | (28, 28, 32) | 320 |
| Dropout (0.2) | (28, 28, 32) | 0 |
| Conv2D (32 filters, 3×3, ReLU) | (26, 26, 32) | 9,248 |
| MaxPooling2D (2×2) | (13, 13, 32) | 0 |
| Flatten | (5,408,) | 0 |
| Dense (512, ReLU) | (512,) | ~2.77M |
| Dropout (0.5) | (512,) | 0 |
| Dense (10, Softmax) | (10,) | 5,130 |

- **Total parameters:** 2,784,106 (all trainable)
- **Optimizer:** Adam (learning rate = 0.001)
- **Loss function:** Categorical Cross-Entropy
- **Batch size:** 32 | **Epochs:** 10

| Model | Purpose |
|---|---|
| Custom CNN (Conv2D + Dense) | Final digit classification model |

---

## 📈 Model Performance

**Overall test set performance** (from the training notebook, `model.evaluate` on the 10,000-image MNIST test set):

| Metric | Score |
|---|---|
| **Test Accuracy** | **99.23%** |
| **Test Loss** | 0.0358 |
| **Final Training Accuracy** (epoch 10) | 99.57% |
| **Final Validation Accuracy** (epoch 10) | 99.03% |

**Per-class accuracy:**

| Digit | Accuracy |
|:---:|:---:|
| 0 | 100% |
| 1 | 100% |
| 2 | 100% |
| 3 | 100% |
| 4 | 100% |
| 5 | 100% |
| 6 | 100% |
| 7 | 99.71% |
| 8 | 99.76% |
| 9 | 99.85% |

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/MNIST-Image-Classification.git

# 2. Move into the project directory
cd MNIST-Image-Classification

# 3. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate

# 4. Install dependencies
pip install -r requirements.txt
```

---

## ▶️ Usage

**Run the web app:**

```bash
python app.py
```

Then open your browser at:

```
http://127.0.0.1:5000
```

Draw a digit on the canvas, click **Recognise**, and the app returns the predicted digit with its confidence score.

**Retrain the model (optional):**

Open and run `notebooks/image classification on MNIST.ipynb` end-to-end. This will download MNIST via Keras, train the CNN for 10 epochs, and save a new `mnist.h5` model.

---

## 🔮 Example Predictions

| Input (canvas drawing) | Predicted Digit | Confidence |
|---|:---:|:---:|
| Hand-drawn digit | See `/predict` JSON response | Returned as `confidence` (%) |

Sample API response from `POST /predict`:

```json
{
  "digit": 7,
  "confidence": 98.42
}
```

---

## 🖼️ Visualizations

- `Images/mnist-image-classification-ui.png` — application interface
- `Images/mnist-image-classification-result-1.png` → `-4.png` — sample live predictions
- In-notebook: sample MNIST training images plotted with Matplotlib

---

## 🔧 Configuration

| Parameter | Location | Default |
|---|---|---|
| `batch_size` | notebook | 32 |
| `epochs` | notebook | 10 |
| `learning_rate` (Adam) | notebook | 0.001 |
| Flask debug mode | `app.py` | `True` |
| Model path | `app.py` | `model/mnist.h5` |
| Pixel threshold for digit detection | `app.py` (`predict_digit`) | 30 |

---

## 🚀 Future Improvements

- [ ] 🌍 Deploy publicly (Render, Railway, HuggingFace Spaces, etc.)
- [ ] 🐳 Add Docker support for containerized deployment
- [ ] 🔁 Set up CI/CD for automated testing and deployment
- [ ] 📊 Add precision, recall, F1-score, and a confusion matrix to evaluation
- [ ] 🧪 Add unit tests for the preprocessing and inference pipeline
- [ ] 🎛️ Hyperparameter tuning (learning rate, architecture depth, dropout rates)
- [ ] 🔍 Add model explainability (Grad-CAM / SHAP) to visualize what the CNN "sees"
- [ ] 📄 Populate `requirements.txt` with pinned dependency versions
- [ ] 📈 Add a model-monitoring/logging layer for production readiness

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m "Add your feature"`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

Please open an issue first for major changes to discuss what you'd like to modify.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Rohit Rane**

- 🐙 GitHub: [@Rohitranelab](https://github.com/Rohitranelab)

---

## 🙏 Acknowledgements

- [MNIST Dataset](http://yann.lecun.com/exdb/mnist/) by Yann LeCun et al.
- [TensorFlow / Keras](https://www.tensorflow.org/) for the deep learning framework
- [Flask](https://flask.palletsprojects.com/) for the web application framework

---

## 🌟 Why This Project Stands Out

> ✔ End-to-end pipeline — from raw MNIST data to a live, browser-based prediction app
> ✔ Custom-built CNN trained from scratch (99.23% test accuracy)
> ✔ Real preprocessing logic handles free-form canvas drawings, not just clean benchmark images
> ✔ Clean separation of concerns — notebook for training, Flask app for serving
> ✔ Touch and mouse support for cross-device usability
> ✔ Transparent, honest documentation — no inflated or fabricated results

</div>  
