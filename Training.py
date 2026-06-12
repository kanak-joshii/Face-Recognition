import cv2
import numpy as np
import os

# Path to dataset
data_path = 'C:/Users/Hp/Desktop/image/'

faces = []
labels = []
names = {}
label_id = 0

print("\nTraining model... Please wait.\n")

# Loop through each person's folder (each folder = one label)
for person_name in os.listdir(data_path):
    person_folder = os.path.join(data_path, person_name)

    # Skip if not a folder
    if not os.path.isdir(person_folder):
        print("Skipping:", person_folder)
        continue

    print(f"Processing folder: {person_name}")
    names[label_id] = person_name

    # Read all images inside the folder
    for img_name in os.listdir(person_folder):
        img_path = os.path.join(person_folder, img_name)

        # Load image as grayscale
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        # Skip unreadable or corrupted files
        if img is None:
            print("Skipped corrupted file:", img_path)
            continue

        # Resize for consistency
        img = cv2.resize(img, (200, 200))

        faces.append(img)
        labels.append(label_id)

    label_id += 1

# Convert labels list to numpy array
labels = np.array(labels)

# Train the LBPH recognizer
model = cv2.face.LBPHFaceRecognizer_create()
model.train(faces, labels)

# Save model + label mapping
model.save("trainer.yml")
np.save("names.npy", names)

print("\nTraining Completed Successfully!")
print("Saved as: trainer.yml and names.npy")
