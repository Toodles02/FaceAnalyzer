import cv2
import time 
import pickle
import os 
import numpy as np 

# Seconds of capturing images for dataest
EMBEDDING_PATH = "../data/embeddings.pkl"

# name: (embeddings, label)
face_dict = {}

# Gets images for dataset, returns images[], name 
def get_face_data(name, duration=10):
    start = time.time() 
    
    images = [] 

    cam = cv2.VideoCapture(0)

    if not cam.isOpened():
        print("Unable to recieve data from camera")
        return None, name 
    while time.time() - start < duration:
        ret, frame = cam.read()
        if not ret:
            print("Unable to recieve data from camera")
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        images.append(frame_rgb)

        elapsed = int(time.time() - start)
        remaining = duration - elapsed 

        frame = cv2.flip(frame, 1)

        cv2.putText(frame, f"Time left: {remaining}s", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Capturing Faces", frame)

        # waitKey lets OpenCV update the window
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows() 
    return images, name 


def load_data():
    if os.path.exists(EMBEDDING_PATH) and os.path.getsize(EMBEDDING_PATH) > 0:
        with open(EMBEDDING_PATH, "rb") as f:
            global face_dict
            face_dict = pickle.load(f) 

def cache():
    with open(EMBEDDING_PATH, "wb") as f:
        pickle.dump(face_dict, f)

def store_embeddings(embeddings, name):
    e = embeddings.numpy() 
    normalized_embeddings = e / np.linalg.norm(e, axis=1, keepdims=True) 
    mean_embedding = np.mean(normalized_embeddings, axis=0)
    face_dict[name] = mean_embedding, normalized_embeddings

def get_embeddings(name):
    if name not in face_dict:
        print("Person doesn't exist")
    else:
        return face_dict[name]

def get_data():
    return face_dict

def get_name(pred):
    for i, n in enumerate(face_dict):
        if pred == i:
            return n
    return ""

def encode_label(name):
    names = list(face_dict.keys())
    if name in names:
        return names.index(name)
    else:
        raise ValueError("That name is not found!")

def remove_name(name):
    if name in face_dict:
        del face_dict[name]

def num_people():
    return len(face_dict)



