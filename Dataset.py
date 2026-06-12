import cv2
import os

# Ask user for name
person_name = input("Enter name: ")

# Path where images will be saved
save_path = f"C:/Users/Hp/Desktop/image/{person_name}"
os.makedirs(save_path, exist_ok=True)

# Start webcam
cap = cv2.VideoCapture(0)
count = 0

print("Move your face slowly: left ↔ right, up ↕ down.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to grayscale for detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Load Haar Cascade
    face_classifier = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    faces = face_classifier.detectMultiScale(gray, 1.3, 5)

    # Detect face and save cropped images
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        face = frame[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        count += 1
        cv2.imwrite(f"{save_path}/{count}.jpg", face)

        cv2.putText(frame, f"Images: {count}", (20, 450),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Dataset Capture", frame)

    # Press Enter to stop OR stop after 120 images
    if cv2.waitKey(1) == 13 or count == 120:
        break

cap.release()
cv2.destroyAllWindows()

print("Dataset Collection Completed")
