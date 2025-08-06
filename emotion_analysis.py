import cv2
from deepface import DeepFace

emotions_tr = {
    "angry": "Kizgin",
    "disgust": "Igrenmis",
    "fear": "Korkmus",
    "happy": "Neseli",
    "sad": "Uzgun",
    "surprise": "Saskin",
    "neutral": "Notr"
}


cap = cv2.VideoCapture(0)
print("Starting... Look at the camera. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)

        emotion = result[0]['dominant_emotion']
        region = result[0]['region'] 
        x, y, w, h = region['x'], region['y'], region['w'], region['h']

        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        emotion_tr = emotions_tr.get(emotion, emotion)
        cv2.putText(frame, f"Mood: {emotion_tr}", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    except Exception as e:
        cv2.putText(frame, "Face not detected", (50, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    cv2.imshow("Smart Mirror - Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
