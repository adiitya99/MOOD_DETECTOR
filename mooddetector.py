import cv2
from fer import FER
from collections import deque
import numpy as np

def draw_label(frame, box, label, score, box_color=(0, 200, 0), text_color=(255, 255, 255)):
    x, y, w, h = box
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    font_scale = 0.8

    # Draw rectangle
    cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2, lineType=cv2.LINE_AA)
    
    # Background rectangle for label
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    cv2.rectangle(frame, (x, y - text_h - 10), (x + text_w + 10, y), box_color, -1, lineType=cv2.LINE_AA)
    
    # Put label text
    text = f"{label.capitalize()}: {score:.2f}"
    cv2.putText(frame, text, (x + 5, y - 5), font, font_scale, text_color, thickness, lineType=cv2.LINE_AA)

def average_emotions(history):
    avg = {}
    for emotion in history[0].keys():
        avg[emotion] = np.mean([frame[emotion] for frame in history])
    return avg

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    detector = FER(mtcnn=True)
    window_title = "😊 Mood Detector: Happy, Sad, Neutral 😊"
    target_moods = ['happy', 'sad', 'neutral']
    emotion_history = deque(maxlen=12)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = detector.detect_emotions(frame)
        if faces:
            # Use emotions of the first detected face for averaging
            emotion_history.append(faces[0]['emotions'])
            avg_emotions = average_emotions(emotion_history)
            filtered_emotions = {k: avg_emotions.get(k, 0) for k in target_moods}
            
            dominant_emotion, score = max(filtered_emotions.items(), key=lambda x: x[1])

            if score > 0.5:
                draw_label(frame, faces[0]['box'], dominant_emotion, score)

        cv2.imshow(window_title, frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
