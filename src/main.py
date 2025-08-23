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
from embeddings import create_embedding
import model
import data
import threading 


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

# Function for multithreading 
    def thread_func(func, button=None, result=False):
        if result:
            update_result("Processing...")
        if button:
            button.config(state="disabled")
        def wrapper():
            try:
                func()
            finally:
                if button:
                    button.config(state="normal")
        threading.Thread(target=wrapper).start() 

# Util Function for Facial Data
    def retrieve_facial_data(seconds=3):
        images, _ = data.get_face_data("", seconds)
        embeddings, _ = create_embedding(images, "")
        return embeddings

# Function to Ppdate Result Label
    def update_result(text):
        resultant_label.config(text=text)

# Function for Recognition Process
    def recognize_person():
        def thread_safe():
            embeddings = retrieve_facial_data()
            name, confidence = model.recognize(embeddings)
            root.after(0, lambda: update_result(f"Result: {name} | {confidence:.2f}"))       
        thread_func(thread_safe, button=recog_button, result=True)


# Function for Verification 
    def verify_person():
        person_name = simpledialog.askstring("Input", "Enter the persons name: ")
        if person_name:
            def thread_safe():
                embeddings = retrieve_facial_data()
                verified, similarity = model.verify(embeddings, person_name)
                root.after(0, lambda: update_result(f"Result: {verified} | {similarity:.2f}"))
            thread_func(thread_safe, button=verify_button, result=True)


# Function for Adding People to Data
    def add_person():
        person_name = simpledialog.askstring("Input", "Enter the persons name: ")
        if person_name:
            def thread_safe():
                embeddings = retrieve_facial_data(10)
                data.store_embeddings(embeddings, person_name)
                if data.num_people() > 1:
                    model.train()
            thread_func(thread_safe, button=add_button, result=False)

# Function for Removing People from Data
    def remove_person():
        person_name = simpledialog.askstring("Input", "Enter the persons name: ")
        if person_name:
            data.remove_name(person_name)



# Widgets for main_frame (outside the function)
    label = tk.Label(main_frame, text="Select options given", font=("Arial", 12))
    label.grid(row=0, column=0, columnspan=2, pady=10)

    edit_people = tk.Button(main_frame, text="Edit People", 
                            command=lambda: show_frame(edit_frame))
    edit_people.grid(row=1, column=0, padx=10, pady=10)
    
    recognition = tk.Button(main_frame, text="Recognition", 
                            command=lambda: show_frame(recognition_frame))
    recognition.grid(row=1, column=1, padx=10, pady=10)

# Widgets for edit_frame
    edit_label = tk.Label(edit_frame, text="Edit People Page", font=("Arial", 12))
    edit_label.grid(row=0, column=0, columnspan=2, pady=10)

# Buttons for add and remove
    add_button = tk.Button(edit_frame, text="Add People", 
                           command=add_person)
    add_button.grid(row=1, column=0, padx=10, pady=10)

    remove_button = tk.Button(edit_frame, text="Remove People", 
                              command=remove_person)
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
    recog_button = tk.Button(recognition_frame, text = "Recognize", 
                             command=recognize_person)
    recog_button.grid(row=1, column=0, padx=10, pady=10)

    verify_button = tk.Button(recognition_frame, text = "Verify", 
                              command=verify_person)
    verify_button.grid(row=1, column=1, padx=10, pady=10)
# Back button to return to main_frame
    back_button = tk.Button(recognition_frame, text="Back", 
                            command=lambda: show_frame(main_frame))
    back_button.grid(row=2, column=1,sticky="e", padx=10, pady=10)

# Show the main frame first    
    show_frame(main_frame)
    
    root.mainloop()

if __name__ == "__main__":
    data.load_data()
    model.load_model() 
    main()
    data.cache()
    model.save_model()

