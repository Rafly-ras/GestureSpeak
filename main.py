import cv2
import mediapipe as mp
from gtts import gTTS
import pygame
import os
import time

pygame.mixer.init()

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

gesture_messages = {
    "ONE": "Halo!",
    "TWO": "Perkenalkan, saya Rafly",
    "FIVE": "Terimakasih",
    "FIST": "Salam kenal"
}

# PRE-GENERATE SUARA SEKALI
if not os.path.exists("sounds"):
    os.makedirs("sounds")

for gesture, text in gesture_messages.items():
    file_path = f"sounds/{gesture}.mp3"
    if not os.path.exists(file_path):   
        tts = gTTS(text=text, lang="id")
        tts.save(file_path)
        print(f"Generated: {file_path}")



last_gesture = None
last_trigger_time = 0
cooldown = 1.0


def detect_gesture(hand_landmarks):
    finger_tips = [8, 12, 16, 20]
    thumb_tip = 4
    landmarks = hand_landmarks.landmark

    fingers = []
    for tip in finger_tips:
        fingers.append(landmarks[tip].y < landmarks[tip - 2].y)

    thumb = landmarks[thumb_tip].x < landmarks[thumb_tip - 2].x

    if fingers == [True, False, False, False]:
        return "ONE"
    elif fingers == [True, True, False, False]:
        return "TWO"
    elif all(fingers) and thumb:
        return "FIVE"
    elif not any(fingers) and not thumb:
        return "FIST"
    return None


while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    gesture = None

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            gesture = detect_gesture(hand)

    now = time.time()

    # PLAY SUARA TANPA GENERATE LAGI
    if gesture and gesture != last_gesture and (now - last_trigger_time > cooldown):
        pygame.mixer.music.stop()

        sound_path = f"sounds/{gesture}.mp3"
        pygame.mixer.music.load(sound_path)
        pygame.mixer.music.play()

        last_gesture = gesture
        last_trigger_time = now

    if gesture is None:
        last_gesture = None

    cv2.imshow("Gesture Recognition", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

pygame.mixer.quit()
cap.release()
cv2.destroyAllWindows()
