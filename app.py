import tkinter as tk
from tkinter import messagebox
import cv2
import numpy as np
import sqlite3
import pickle
from datetime import datetime
import os

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer/trained_model.yml")

with open("trainer/labels.pickle", "rb") as f:
    labels = pickle.load(f)

def init_db():
    conn = sqlite3.connect("logs.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS login_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            datetime TEXT,
            status TEXT
        )
    """)
    conn.commit()
    conn.close()

def log_access(name, status):
    conn = sqlite3.connect("logs.db")
    cursor = conn.cursor()
    cursor.execute("INSERT INTO login_logs (name, datetime, status) VALUES (?, ?, ?)",
                   (name, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), status))
    conn.commit()
    conn.close()

def recognize():
    cap = cv2.VideoCapture(0)
    success = False
    while True:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (200, 200))
            id_, conf = recognizer.predict(face)
            if conf < 50:
                name = labels[id_]
                log_access(name, "Success")
                cap.release()
                cv2.destroyAllWindows()
                messagebox.showinfo("Login Successful", f"Welcome, {name}!")
                success = True
                break
            else:
                name = "Unknown"
                log_access(name, "Failed")

        if cv2.waitKey(1) == 13 or success:
            break

    cap.release()
    cv2.destroyAllWindows()

init_db()
root = tk.Tk()
root.title("Face Recognition Login")
root.geometry("400x250")

tk.Label(root, text="Welcome to Face Login System", font=("Arial", 14)).pack(pady=20)
tk.Button(root, text="Start Face Recognition Login", font=("Arial", 12), command=recognize).pack(pady=20)
tk.Button(root, text="Exit", font=("Arial", 12), command=root.quit).pack(pady=10)

root.mainloop()
