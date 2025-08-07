import cv2
import numpy as np
import mediapipe as mp
import time

# Mediapipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# Button class with rounded keys
class Button:
    def __init__(self, x, y, w, h, text):
        self.pos = (x, y)
        self.size = (w, h)
        self.text = text

    def draw(self, img, hover=False):
        x, y = self.pos
        w, h = self.size
        color = (80, 80, 80) if not hover else (0, 150, 255)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, -1, lineType=cv2.LINE_AA)
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 255, 255), 2, lineType=cv2.LINE_AA)
        font_scale = 1.2 if len(self.text) == 1 else 0.8
        text_size = cv2.getTextSize(self.text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0]
        text_x = x + (w - text_size[0]) // 2
        text_y = y + (h + text_size[1]) // 2
        cv2.putText(img, self.text, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)

    def is_hovered(self, px, py):
        x, y = self.pos
        w, h = self.size
        return x < px < x + w and y < py < y + h

# Keyboard layout
keyboard_layout = [
    ['Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O', 'P'],
    ['A', 'S', 'D', 'F', 'G', 'H', 'J', 'K', 'L'],
    ['Z', 'X', 'C', 'V', 'B', 'N', 'M', 'BACK'],
    ['SPACE', 'ENTER']
]

# Create buttons
buttons = []
typed_text = ""
start_y = 160
key_w, key_h = 100, 80
gap = 15

for row_idx, row in enumerate(keyboard_layout):
    start_x = 100
    for key in row:
        width = key_w * 5 if key == "SPACE" else key_w * 2 if key == "ENTER" else key_w
        buttons.append(Button(start_x, start_y + row_idx * (key_h + gap), width, key_h, key))
        start_x += width + gap

# Long press tracking
hovered_button = None
hover_start_time = 0
hover_threshold = 2  # seconds

# Open camera
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    h, w, _ = img.shape
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    # Draw text area
    cv2.rectangle(img, (60, 40), (1200, 120), (20, 20, 20), -1, lineType=cv2.LINE_AA)
    cv2.putText(img, typed_text[-50:], (80, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)

    # Draw all buttons
    current_hover = None
    finger_pos = None
    for button in buttons:
        button.draw(img)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            lm = hand_landmarks.landmark
            lm_list = [(int(lm[i].x * w), int(lm[i].y * h)) for i in range(21)]

            x1, y1 = lm_list[8]   # index finger tip
            finger_pos = (x1, y1)
            cv2.circle(img, finger_pos, 12, (0, 255, 0), cv2.FILLED)

            for button in buttons:
                if button.is_hovered(x1, y1):
                    current_hover = button
                    break

            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # Long press logic
    if current_hover:
        current_hover.draw(img, hover=True)
        if hovered_button != current_hover:
            hovered_button = current_hover
            hover_start_time = time.time()
        else:
            if time.time() - hover_start_time >= hover_threshold:
                key = hovered_button.text
                if key == 'BACK':
                    typed_text = typed_text[:-1]
                elif key == 'SPACE':
                    typed_text += ' '
                elif key == 'ENTER':
                    typed_text += '\n'
                else:
                    typed_text += key
                hovered_button = None  # prevent repeat
                hover_start_time = 0
    else:
        hovered_button = None
        hover_start_time = 0

    # Show everything
    cv2.imshow("Virtual Keyboard (Long Press)", img)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
