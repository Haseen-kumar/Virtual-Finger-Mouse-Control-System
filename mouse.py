import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
import math

# Initialize
wScr, hScr = pyautogui.size()
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# For smoothing
plocX, plocY = 0, 0
clocX, clocY = 0, 0
smoothening = 10  # More smoothing

# Click logic
click_delay = 1.5  # Longer delay between clicks
last_click_time = 0

# Drag mode flag
drag_mode = False

# Helper
def distance(p1, p2):
    return math.hypot(p2[0]-p1[0], p2[1]-p1[1])

# Loop
while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:
        handLms = results.multi_hand_landmarks[0]
        lmList = []
        for id, lm in enumerate(handLms.landmark):
            h, w, _ = img.shape
            cx, cy = int(lm.x * w), int(lm.y * h)
            lmList.append((cx, cy))

        mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

        if lmList:
            # Fingertips
            x1, y1 = lmList[8]    # index
            x2, y2 = lmList[4]    # thumb
            x3, y3 = lmList[12]   # middle

            # Convert to screen coordinates
            x = np.interp(x1, (100, 540), (0, wScr))
            y = np.interp(y1, (100, 380), (0, hScr))

            clocX = plocX + (x - plocX) / smoothening
            clocY = plocY + (y - plocY) / smoothening
            pyautogui.moveTo(clocX, clocY)
            plocX, plocY = clocX, clocY

            # Distances
            dist_thumb_index = distance((x1, y1), (x2, y2))
            dist_index_middle = distance((x1, y1), (x3, y3))

            # Pinch Click (less sensitive)
            if dist_thumb_index < 50:
                if time.time() - last_click_time > click_delay:
                    pyautogui.click()
                    last_click_time = time.time()
                    cv2.putText(img, 'Left Click', (x1, y1 - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Right Click (less sensitive)
            elif dist_index_middle < 40:
                if time.time() - last_click_time > click_delay:
                    pyautogui.rightClick()
                    last_click_time = time.time()
                    cv2.putText(img, 'Right Click', (x1, y1 - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Dragging (still allows smooth drag)
            if dist_thumb_index < 35:
                if not drag_mode:
                    pyautogui.mouseDown()
                    drag_mode = True
                    cv2.putText(img, 'Dragging', (x1, y1 - 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            else:
                if drag_mode:
                    pyautogui.mouseUp()
                    drag_mode = False

    cv2.imshow("Finger Mouse", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
