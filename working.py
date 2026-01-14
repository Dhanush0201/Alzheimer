import tkinter as tk
from tkinter import filedialog
from tkinter import messagebox
from PIL import Image, ImageTk
import os
import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model

# load the trained model
model = load_model('alz_model.h5')


# function to check if the file is an MRI image
def is_mri_image(file_path):
    # check the file extension to see if it is a valid image format
    valid_extensions = ['.jpg', '.jpeg', '.png']
    if not any(file_path.lower().endswith(ext) for ext in valid_extensions):
        return False

    # check if the image dimensions are valid for an MRI image
    image = Image.open(file_path)
    width, height = image.size
    if width != 176 or height != 208:
        return False

    # check if the image mode is valid for an MRI image
    if image.mode != 'L':
        return False

    # if all checks pass, then return True
    return True


# function to predict the class of an MRI image
def predict():
    class_names = ['Mild_Demented', 'Moderate_Demented', 'Non_Demented', 'Very_Mild_Demented']
    global image_label, result_label
    file_path = filedialog.askopenfilename()
    #     if not file_path:
    #         messagebox.showwarning("Warning", "Please select an image.")
    #         return
    #     if not is_mri_image(file_path):
    #         messagebox.showerror("Error", "Invalid image. Please select an MRI image.")
    #         return
    image = tf.keras.preprocessing.image.load_img(file_path)
    image = tf.image.resize(image, (128, 128))
    input_array = tf.keras.preprocessing.image.img_to_array(image)
    input_array = np.array([input_array])
    pred = model.predict(input_array)
    res = np.argmax(pred)
    re1 = class_names[res]
    result_label.configure(text="Predicted class: " + re1, font=("Helvetica", 16))

    # Display the image
    img = Image.open(file_path)
    img = img.resize((150, 150))
    photo = ImageTk.PhotoImage(img)
    image_label.configure(image=photo)
    image_label.image = photo


# create the main window
# Tk() is constructor to create a main window of your application
root = tk.Tk()
root.title("Image Classification")
root.geometry("1920x1080")

# Check if the GIF file exists before loading it
gif_path = os.path.join(os.getcwd(), r"D:\majorprojectcode\Project Code\3D-Brain-Illustration.gif")
if not os.path.exists(gif_path):
    messagebox.showerror("Error", f"GIF file not found: {gif_path}")
    root.destroy()
else:
    image = Image.open(gif_path)
    frames = []
    try:
        while True:
            frames.append(ImageTk.PhotoImage(image))
            image.seek(len(frames))
    except EOFError:
        pass

# Adjust the label to display the GIF as a full background
label = tk.Label(root)
label.place(relx=0, rely=0, relwidth=1, relheight=1)

# Define a function to update the animation frames
def update_animation(frame):
    label.config(image=frames[frame])
    frame = (frame + 1) % len(frames)
    root.after(50, update_animation, frame)

# Start the animation
root.after(0, update_animation, 1)

# Adjust the layout of other widgets to display on top of the background
title_label = tk.Label(root, text="Alzheimer's Disease Classification", font=("Helvetica", 32), bg="white")
title_label.place(relx=0.5, rely=0.05, anchor="center")

select_button = tk.Button(root, text="Select Image", font=("Helvetica", 18), command=predict)
select_button.place(relx=0.5, rely=0.15, anchor="center")

image_label = tk.Label(root, bg="white")
image_label.place(relx=0.5, rely=0.4, anchor="center")

result_label = tk.Label(root, text="", bg="white")
result_label.place(relx=0.5, rely=0.7, anchor="center")

root.mainloop()