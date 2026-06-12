import cv2
import os

# Load Haar cascade
face_classifier = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Function to extract face from frame
def extract_face(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, 1.3, 5)
    if faces is ():
        return None
    for (x, y, w, h) in faces:
        return img[y:y+h, x:x+w]

# Get user name for labeling
user_name = input("Enter your name: ")
path = f"dataset/{user_name}"
os.makedirs(path, exist_ok=True)

cap = cv2.VideoCapture(0)
count = 0

while True:
    ret, frame = cap.read()
    if extract_face(frame) is not None:
        count += 1
        face = cv2.resize(extract_face(frame), (200, 200))
        face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        file_name_path = f"{path}/{count}.jpg"
        cv2.imwrite(file_name_path, face)
        cv2.putText(frame, str(count), (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow('Face Cropper', frame)
    else:
        print("Face not found")

    if cv2.waitKey(1) == 13 or count == 100:
        break

cap.release()
cv2.destroyAllWindows()
print("Face collection completed.")
