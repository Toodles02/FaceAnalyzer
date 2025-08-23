# (embedding, label) 
# 3. Cosine similarity for verification with threshold
# 4. Train a SVM on embeddings for classification 

import numpy as np
import data 
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
import os 

svm = None 
MODEL_PATH = "../data/model.pkl"

#done
def train():
    embeddings, labels = get_training_data()

    X_train, X_test, y_train, y_test = train_test_split(
        embeddings, labels, test_size=0.2, stratify=labels
    )

    global svm 
    # Regularization 'C' parameter for less fitting to solve overfitting
    # Helps model generalize 
    svm = SVC(kernel='linear', probability=True, C=1.0)
    svm.fit(X_train, y_train)

    y_pred = svm.predict(X_test)
    acc = accuracy_score(y_test, y_pred) * 100
    print(f"Model Accuracy: {acc:.2f}%")



# returns embeddings, labels
def get_training_data():
    dt = data.get_data()  
    
    all_embeddings = []
    all_labels = []

    for name, (_, embeddings) in dt.items():
        all_embeddings.append(embeddings)
        all_labels.append(np.full(embeddings.shape[0], data.encode_label(name)))

    embeddings = np.vstack(all_embeddings)
    labels = np.hstack(all_labels)
    
    return embeddings, labels

# returns name, confidence
def recognize(embeddings):

    if not svm:
        return "", 0

    e = average_embeddings(embeddings.numpy())

    pred_class = svm.predict(e.reshape(1, -1))[0]
    proba = svm.predict_proba(e.reshape(1, -1))[0]
    name = data.get_name(pred_class)

    confidence = np.max(proba)
    return name, confidence

# Gets the average embedding
# embeddings are a 2d array [
# [], [], []....
#]
# compute the mean along rows, which results in only columns
def average_embeddings(embeddings):
    norms = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    return np.mean(norms, axis=0)


# Returns T or F, similarity 
def verify(embeddings, name, threshold=0.6):
    
    embedding = average_embeddings(embeddings.numpy())

    dt = data.get_data() 
    if name not in dt:
        return False, 0.0
    
    for n, t in dt.items(): 
        if n != name:
            continue 
        e, _ = t # e is the already normalized embedding
        similarity = cosine_similarity(
        embedding.reshape(1, -1),
        e.reshape(1, -1)
        )[0][0]
        if similarity >= threshold:
            return True, similarity
            
    return False, 0.0


def load_model():
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 0:
        with open(MODEL_PATH, "rb") as f:
            global svm 
            svm = pickle.load(f)
def save_model():
    if svm:
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(svm, f)
        