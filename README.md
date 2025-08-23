# FaceAnalyzer

FaceAnalyzer is a Python desktop application that demonstrates real-time **face recognition**, **verification**, and **data management** using computer vision and deep learning. It integrates **OpenCV**, **FaceNet**, and **SVM classification** into a Tkinter-based GUI for interactive use.

---

## Features

1. **Real-Time Face Data Capture**
   - Collect facial images from a webcam.
   - Preprocess images and convert to embeddings using **FaceNet**.
   - Supports multiple images per person for better recognition accuracy.

2. **Face Embeddings & Storage**
   - Generates normalized embeddings for each face.
   - Stores embeddings and mean embeddings in a pickle database (`embeddings.pkl`).
   - Supports adding, removing, and listing people in the database.

3. **Face Recognition**
   - Computes embeddings from live camera feed.
   - Uses a live-trained **SVM** classifier to identify individuals.
   - Returns recognized person’s name with a confidence score.

4. **Face Verification**
   - Verifies whether a person matches a stored individual.
   - Uses **cosine similarity** between embeddings.
   - Returns a boolean result and similarity score.

5. **Interactive GUI**
   - Multi-page Tkinter interface:
     - **Main Menu**: Navigate to edit or recognition features.
     - **Edit People**: Add or remove people.
     - **Recognition Page**: Recognize or verify faces in real-time.
   - Heavy operations run in **background threads** to keep the GUI responsive.
   - Displays real-time feedback.

6. **Persistence**
   - Saves embeddings to `embeddings.pkl`.
   - Saves trained SVM classifier to `model.pkl`.
   - Quick reload on restart.

---

## Technology Stack

- **Python 3.10+**
- **OpenCV**: Camera access and image preprocessing.
- **FaceNet (facenet-pytorch)**: Extracts 512-dimensional face embeddings.
- **PyTorch**: Deep learning inference.
- **NumPy**: Vectorized operations on embeddings.
- **scikit-learn**: SVM classifier for recognition.
- **Tkinter**: Desktop GUI framework.
- **Pickle**: Save and load embeddings and trained models.

---

## Installation

```bash
# Clone the repository
git clone https://github.com/<your_username>/FaceAnalyzer.git
cd FaceAnalyzer

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # macOS/Linux

# Install dependencies
# I recommend installing torch manually based on your device and usage of cuda
# I would remove pip install torch from requirements.txt, then run the following:
pip install -r requirements.txt

# For facenet-pytorch, earlier version of numpy are required
# Pillow may raise an error with the version facenet tries to install,
# try to use the later versions 
