import cv2
import mediapipe as mp
import time
import pyautogui

scroll_speed=300
scroll_delay=1
cam_width, cam_height=640, 480

mp_hands=mp.solutions.hands
hands=mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw=mp.solutions.drawing_utils

def detect_gesture(landmarks, handedness):
    fingers = []
    tips=[mp_hands.HandLandmark.THUMB_TIP,mp_hands.HandLandmark.INDEX_FINGER_TIP,mp_hands.HandLandmark.MIDDLE_FINGER_TIP,mp_hands.HandLandmark.RING_FINGER_TIP,mp_hands.HandLandmark.PINKY_TIP]
    for tip in tips[1:]:
        if landmarks[tip].y < landmarks[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)
    thumb_tip = landmarks[mp_hands.HandLandmark.THUMB_TIP]
    thumb_ip = landmarks[mp_hands.HandLandmark.THUMB_IP]
    if (handedness == "Right" and thumb_tip.x > thumb_ip.x) or (handedness == "Left" and thumb_tip.x < thumb_ip.x):
        fingers.append(1)
    else:
        fingers.append(0)
    if sum(fingers) >= 4:
        return "open"
    elif sum(fingers) == 0:
        return "fist"
    else:
        return "none"

cap = cv2.VideoCapture(0)
cap.set(3, cam_width)
cap.set(4, cam_height)

last_scroll = 0
p_time = 0
prev_state = "none"

while cap.isOpened():
    success, img = cap.read()
    if not success:
        break
    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks and results.multi_handedness:
        for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
            hand_label = results.multi_handedness[i].classification[0].label
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            gesture = detect_gesture(hand_landmarks.landmark, hand_label)
            current_time = time.time()
            if gesture != prev_state and current_time - last_scroll > scroll_delay:
                if prev_state == "fist" and gesture != "fist":
                    pyautogui.scroll(scroll_speed)
                elif gesture == "fist":
                    pyautogui.scroll(-scroll_speed)
                last_scroll = current_time
            prev_state = gesture

    c_time = time.time()
    fps = 1 / (c_time - p_time) if c_time != p_time else 0
    p_time = c_time
    cv2.putText(img, f'FPS: {int(fps)}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Gesture Scroll Control", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()