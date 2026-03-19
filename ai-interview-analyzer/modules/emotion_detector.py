import cv2
import numpy as np
import os

EMOTIONS = ['Angry', 'Disgusted', 'Fearful', 'Happy', 'Neutral', 'Sad', 'Confident']
EMOTION_COLORS = {
    'Confident': (0, 255, 0),
    'Happy':     (0, 255, 128),
    'Neutral':   (255, 255, 0),
    'Surprised': (0, 165, 255),
    'Fearful':   (0, 0, 255),
    'Disgusted': (128, 0, 255),
    'Angry':     (0, 0, 200),
    'Sad':       (200, 100, 0),
}

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


class EmotionDetector:
    def __init__(self, model_path='models/emotion_model.h5'):
        self.model = None
        if os.path.exists(model_path):
            try:
                from tensorflow.keras.models import load_model
                self.model = load_model(model_path)
                print(f"[EmotionDetector] Model loaded from {model_path}")
            except Exception as e:
                print(f"[EmotionDetector] Could not load model: {e}")
        else:
            print("[EmotionDetector] No model found — using demo mode.")

    def predict_emotion(self, face_roi):
        """Predict emotion from face ROI."""
        if self.model is None:
            # Demo: cycle through emotions
            import random
            return random.choices(
                EMOTIONS,
                weights=[5, 3, 8, 20, 30, 5, 29]
            )[0]
        try:
            face = cv2.resize(face_roi, (48, 48))
            face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            face = face.astype('float32') / 255.0
            face = np.expand_dims(face, axis=[0, -1])
            preds = self.model.predict(face, verbose=0)
            return EMOTIONS[np.argmax(preds)]
        except Exception:
            return 'Neutral'

    def process_frame(self, frame):
        """Detect faces, predict emotion, draw overlay."""
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = FACE_CASCADE.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

        detected_emotion = None
        for (x, y, w, h) in faces:
            face_roi = frame[y:y+h, x:x+w]
            emotion  = self.predict_emotion(face_roi)
            detected_emotion = emotion
            color    = EMOTION_COLORS.get(emotion, (255, 255, 255))

            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

            # Draw label background
            label = f"{emotion}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame, (x, y-th-10), (x+tw+10, y), color, -1)
            cv2.putText(frame, label, (x+5, y-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        # HUD overlay
        cv2.putText(frame, "AI Interview Analyzer",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"Faces detected: {len(faces)}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        if detected_emotion:
            cv2.putText(frame, f"Emotion: {detected_emotion}",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        EMOTION_COLORS.get(detected_emotion, (255,255,255)), 2)

        return frame, detected_emotion
