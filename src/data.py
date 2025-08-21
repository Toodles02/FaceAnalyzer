import cv2
import time 
import pickle

# Seconds of capturing images for dataest
EMBEDDING_PATH = "..data/embeddings.pkl"

# name: (embeddings, label)
face_dict = {}

# Gets images for dataset, returns images[], name 
def get_face_data(name, duration=10):
    start = time.time() 
    
    images = [] 

    cam = cv2.VideoCapture(0)

    if not cam:
        print("Unable to recieve data from camera")
        return None, name 
    while time.time() - start < duration:
        ret, frame = cam.read()
        if not ret:
            print("Unable to recieve data from camera")
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        images.append(frame_rgb)

    return images, name 


def load_data():
    with open(EMBEDDING_PATH, "rb") as f:
        global face_dict
        face_dict = pickle.load(f) 

def cache():
    with open(EMBEDDING_PATH, "wb") as f:
        pickle.dump(face_dict, f)

def store_embeddings(embeddings, name):
    i = len(face_dict) + 1 
    face_dict[name] = embeddings, i

def get_embeddings(name):
    if name not in face_dict:
        print("Person doesn't exist")
    else:
        return face_dict[name]

def get_data():
    return face_dict

def get_name(encoding):
    for i, n, _ in enumerate(face_dict):
        if encoding == i:
            return n
    return ""

def remove_name(name):
    if name in face_dict:
        del face_dict[name]



