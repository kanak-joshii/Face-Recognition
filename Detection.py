import cv2
import numpy as np

# Load trained LBPH model
model = cv2.face.LBPHFaceRecognizer_create()
model.read("trainer.yml")

# Load names mapping
names = np.load("names.npy", allow_pickle=True).item()

# Load Haar Cascade for face detection
face_classifier = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def face_detector(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        return img, None

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

        roi = gray[y:y + h, x:x + w]
        roi = cv2.resize(roi, (200, 200))

        return img, roi


# Start webcam
cap = cv2.VideoCapture(0)
print("\nFace Recognition running... Press ENTER to exit.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    image, face = face_detector(frame)

    try:
        # Predict using LBPH model
        label, confidence_val = model.predict(face)

        # Convert to readable percentage
        confidence = int(100 * (1 - confidence_val / 300)) if confidence_val < 500 else 0

        threshold = 75  # Adjust if needed

        if confidence > threshold:
            name = names[label]
            text = f"{name} ({confidence}%)"
            color = (0, 255, 0)
        else:
            text = f"Unknown ({confidence}%)"
            color = (0, 0, 255)

        cv2.putText(
            image, text, (20, 450),
            cv2.FONT_HERSHEY_COMPLEX, 1, color, 2
        )
        cv2.imshow("Face Recognition", image)

    except:
        cv2.putText(
            frame, "Face Not Found", (20, 450),
            cv2.FONT_HERSHEY_COMPLEX, 1, (255, 0, 0), 2
        )
        cv2.imshow("Face Recognition", frame)

    # Press ENTER to exit
    if cv2.waitKey(1) == 13:
        break

cap.release()
cv2.destroyAllWindows()
print("\nRecognition stopped.\n")
