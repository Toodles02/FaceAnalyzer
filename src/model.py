# (embedding, label) 
# 3. Cosine similarity for verification with threshold
# 4. Train a SVM on embeddings for classification 

import numpy as np
import torch 
from sklearn.metrics.pairwise import cosine_similarity
from data import get_data, get_name
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import pickle

svm = None 
MODEL_PATH = "..data/model.pkl"

#done
def train():
    normalized_embeddings, labels = get_embeddings()

    X_train, X_test, y_train, y_test = train_test_split(
        normalized_embeddings, labels, test_size=0.2, stratify=labels
    )

    global svm 
    svm = SVC(kernel='linear', probability=True)
    svm.fit(X_train, y_train)

    y_pred = svm.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{acc}")



# returns embeddings, labels
def get_embeddings():
    data = get_data() 
    
    all_embeddings = []
    all_labels = []

    for _, (embeddings, label) in data.items():
        all_embeddings.append(embeddings.numpy())
        all_labels.append(np.full(embeddings.shape[0], label))

    embeddings = np.vstack(all_embeddings)
    labels = np.hstack(all_labels)

    normalized_embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    
    return normalized_embeddings, labels

# returns name, confidence
def recognize(embeddings):
    es = processAll(embeddings)

    e = np.mean(es, axis=0)

    pred_class = svm.predict(e.reshape(1, -1))[0]
    proba = svm.predict_proba(e.reshape(1, -1))[0]
    name = get_name(pred_class)

    confidence = np.max(proba)
    return name, confidence


def processAll(embeddings):
    es = [] 
    for e in embeddings:
        es.append(process(e))
    return np.vstack(es) # stack into 2d numpy array

def process(embedding):
    e = embedding.numpy()   
    return e / np.linalg.norm(e) 

# returns T or F, similarity 
# embeddings are a 2d array [
# [], [], []....
#]
# compute the mean along rows, which results in only columns
def verify(embeddings, name, threshold=0.6):

    embedding = np.mean(processAll(embeddings), axis=0)

    data = get_data() 
    if name not in data:
        return False, 0.0
    
    for n, t in data.items(): 
        if n != name:
            continue 
        es, _ = t 
        e = np.mean(processAll(es), axis=0)
        similarity = cosine_similarity(
        embedding.reshape(1, -1),
        e.reshape(1, -1)
        )[0][0]
        if similarity >= threshold:
            return True, similarity
            
    return False, 0.0


def load_model():
    with open(MODEL_PATH, "rb") as f:
        global svm 
        svm = pickle.load(f) 

def save_model():
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(svm, f)
        