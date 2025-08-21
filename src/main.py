# libraries
# opencv, facenet-pytqorch, scipy 
# Steps
# 1. Collect person facial data 200-500 images
# 2. Load pretrained model, detect face & alignment
# and store (embedding, label) in a dataset embeddings.pkl
# 3. Cosine similarity for verification with threshold
# 4. Train a SVM on embeddings for classification 
# 5. Create the application (front-end) layer with tkinter
# 6. Polish and document the project on github

import tkinter as tk
from tkinter import simpledialog
from data import get_face_data, remove_name, store_embeddings
from embeddings import create_embedding
from model import train, verify, recognize

def main():
    root = tk.Tk()
    root.title("Face Analyzer")

# Making root expandable
    root.rowconfigure(0, weight=1)
    root.columnconfigure(0, weight=1)

# Frame 1: Landing Page
    main_frame = tk.Frame(root)
    main_frame.grid(row=0, column=0, sticky="nsew")

    main_frame.rowconfigure(0, weight=1)
    main_frame.rowconfigure(1, weight=1)
    main_frame.columnconfigure(0, weight=1)
    main_frame.columnconfigure(1, weight=1)

# Frame 2: Edit Page
    edit_frame = tk.Frame(root)
    edit_frame.grid(row=0, column=0, sticky="nsew")

    edit_frame.rowconfigure(0, weight=1)
    edit_frame.rowconfigure(1, weight=1)
    edit_frame.columnconfigure(0, weight=1)
    edit_frame.columnconfigure(1, weight=1)

# Frame 3: Recognition Page
    recognition_frame = tk.Frame(root)
    recognition_frame.grid(row=0, column=0, sticky="nsew")

    recognition_frame.rowconfigure(0, weight=1)
    recognition_frame.rowconfigure(1, weight=1)
    recognition_frame.columnconfigure(0, weight=1)
    recognition_frame.columnconfigure(1, weight=1)


# Function for frame switching
    def show_frame(frame):
        frame.tkraise()

# Function for Recognition Process
    def recog():
        person_name = simpledialog.askstring("Input", "Enter the persons name: ")
        if person_name:
            images, _ = get_face_data(person_name)
            embeddings, _ = create_embedding(images, person_name)           
            name, confidence = recognize(embeddings)
            resultant_label.config(text=f"Result: {name} | {confidence:.2f}")

    def verify_person():
        person_name = simpledialog.askstring("Input", "Enter the persons name: ")
        if person_name:
            images, _ = get_face_data(person_name)
            embeddings, _ = create_embedding(images, person_name)
            verified, similarity = verify(embeddings, person_name)
            resultant_label.config(text=f"Result: {verified} | {similarity:.2f}")

    def add_person():
        person_name = simpledialog.askstring("Input", "Enter the persons name: ")
        if person_name:
            images, _ = get_face_data(person_name)
            embeddings, _ = create_embedding(images, person_name)
            store_embeddings(embeddings, person_name)
            train()

    def remove_person():
        person_name = simpledialog.askstring("Input", "Enter the persons name: ")
        if person_name:
            remove_name(person_name)

# Widgets for main_frame (outside the function)
    label = tk.Label(main_frame, text="Select options given", font=("Arial", 12))
    label.grid(row=0, column=0, columnspan=2, pady=10)

    edit_people = tk.Button(main_frame, text="Edit People", command=lambda: show_frame(edit_frame))
    edit_people.grid(row=1, column=0, padx=10, pady=10)
    
    recognition = tk.Button(main_frame, text="Recognition", command=lambda: show_frame(recognition_frame))
    recognition.grid(row=1, column=1, padx=10, pady=10)

# Widgets for edit_frame
    edit_label = tk.Label(edit_frame, text="Edit People Page", font=("Arial", 12))
    edit_label.grid(row=0, column=0, columnspan=2, pady=10)

# Buttons for add and remove
    add_button = tk.Button(edit_frame, text="Add People", command=add_person)
    add_button.grid(row=1, column=0, padx=10, pady=10)

    remove_button = tk.Button(edit_frame, text="Remove People", command=remove_person)
    remove_button.grid(row=1, column=1, padx=10, pady=10)

# Back button to return to main_frame
    back_button = tk.Button(edit_frame, text="Back", command=lambda: show_frame(main_frame))
    back_button.grid(row=2, column=1,sticky="e", padx=10, pady=10)

# Label for recognition page
    rec_label = tk.Label(recognition_frame, text="Recognition Page", font=("Arial", 12))
    rec_label.grid(row=0, column=0, columnspan=2, pady=10)
    resultant_label = tk.Label(recognition_frame, text="Result: ", font=("Arial", 10))
    resultant_label.grid(row=2, column=0, columnspan=2, pady=10)
# Buttons for recognize and verify
    recog_button = tk.Button(recognition_frame, text = "Recognize", command=recog)
    recog_button.grid(row=1, column=0, padx=10, pady=10)

    verify_button = tk.Button(recognition_frame, text = "Verify", command=verify_person)
    verify_button.grid(row=1, column=1, padx=10, pady=10)
# Back button to return to main_frame
    back_button = tk.Button(recognition_frame, text="Back", command=lambda: show_frame(main_frame))
    back_button.grid(row=2, column=1,sticky="e", padx=10, pady=10)

# Show the main frame first    
    show_frame(main_frame)
    
    root.mainloop()

if __name__ == "__main__":
    main()

