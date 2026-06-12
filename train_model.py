import cv2
import numpy as np
from os import listdir
from os.path import isfile, join
import os
import pickle

data_path = 'dataset/'
faces = []
labels = []
label_map = {}

label_id = 0

# Loop through each folder/user in dataset/
for user_folder in os.listdir(data_path):
    user_path = os.path.join(data_path, user_folder)
    if not os.path.isdir(user_path):
        continue

    label_map[label_id] = user_folder

    for image_file in listdir(user_path):
        image_path = join(user_path, image_file)
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        faces.append(np.asarray(img, dtype=np.uint8))
        labels.append(label_id)
    label_id += 1

# Convert to NumPy array
labels = np.asarray(labels, dtype=np.int32)

# Train LBPH model
model = cv2.face.LBPHFaceRecognizer_create()
model.train(faces, labels)
os.makedirs('trainer', exist_ok=True)
model.save('trainer/trained_model.yml')

# Save label mapping
with open('trainer/labels.pickle', 'wb') as f:
    pickle.dump(label_map, f)

print("Model training complete and saved.")
