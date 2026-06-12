# Face Recognition Security System

A real-time face recognition login app built with Python, OpenCV, and Tkinter. Stores login logs in SQLite and uses the LBPH algorithm.

## Features
- Face data collection using webcam
- Face recognition and user login
- GUI interface using Tkinter
- Login attempts saved in SQLite
- Trained model using OpenCV's LBPH

## How to Use
1. Run `collect_data.py` to collect face images (100 per person)
2. Run `train_model.py` to train the recognition model
3. Run `app.py` to start the face login system
4. Logs are stored in `logs.db`

## Install
