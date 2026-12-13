import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp

# Use the model supplied by google apis
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = Path("hand_landmarker.task")

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),         #thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         #index
    (5, 9), (9, 10), (10, 11), (11, 12),    #middle
    (9, 13), (13, 14), (14, 15), (15, 16),  #ring
    (13, 17), (17, 18), (18, 19), (19, 20), #pinky
    (0, 17),                                #palm edge
    ]

# Check if the model file can be retrieved
if not MODEL_PATH.exists():
    print("Downloading hand model...")
    (urllib.request.urlretrieve(MODEL_URL, MODEL_PATH))

# Create the hand landmarker
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2,
)

#Start video 
cap = cv2.VideoCapture(0)


with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        
        frame = cv2.flip(frame, 1) #mirror the frame first so the drawing matches

        h, w, _ = frame.shape

        # format the image (colour channels + pixel array format for MediaPipe)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        #runs the model in milliseconds
        result=landmarker.detect_for_video(image, int(time.time() * 1000))

        #Draw results???????
        for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
            points = [(int(p.x * w), int(p.y * h)) for p in landmarks]

            #draw line between each pair in CONNECTIONS and a dot at each point
            for a, b in CONNECTIONS:
                cv2.line(frame, points[a], points[b], (255, 160, 210), 2)
            for point in points:
                cv2.circle(frame, point, 4, (185, 255, 65), -1)
            
            #handedness = model's guess for the hand (swap)
            label = handedness[0].category_name
            label = "Right" if label == "Left" else "Left"
            cv2.putText(frame, label, (points[0][0], points[0][1] + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        #imshow shows the frame in a window
        cv2.imshow("Hand Tracking", frame)
        # Wait 1ms for kep press, keep the key code and if it's q or Esc then break
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

#stop using the camera + closes window
cap.release()
cv2.destroyAllWindows()