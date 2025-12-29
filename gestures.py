import cv2
import mediapipe as mp
import pyautogui
import math

# Guard against mediapipe versions that removed the classic `solutions` API.
if not hasattr(mp, "solutions"):
    raise ImportError(
        "Installed mediapipe has no `solutions` API. Install a compatible version, e.g. "
        "`pip install \"mediapipe<0.11\"` (0.10.x)."
    )

# Initialize MediaPipe Hand tracking
mp_hands = mp.solutions.hands
# Faster config: lower complexity and confidence thresholds to speed up inference on slow PCs.
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    model_complexity=0,
)
mp_draw = mp.solutions.drawing_utils

# Disable PyAutoGUI fail-safe (use with caution)
pyautogui.FAILSAFE = False

cap = cv2.VideoCapture(0)
# Use a lower resolution to reduce per-frame compute load.
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

def get_distance(p1, p2):
    return math.hypot(p2.x - p1.x, p2.y - p1.y)

print("GHOST-HAND Active. Controls:")
print("- Merge Index & Middle: Minimize All (Win+D)")
print("- Swipe Left/Right: Switch App (Alt+Tab)")

frame_idx = 0
results = None

while cap.isOpened():
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)  # Flip for mirror effect

    # Process every other frame to improve responsiveness on slow machines.
    if frame_idx % 2 == 0:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)
    frame_idx += 1
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Get specific finger landmarks
            index_tip = hand_landmarks.landmark[8]
            middle_tip = hand_landmarks.landmark[12]
            thumb_tip = hand_landmarks.landmark[4]
            
            # 1. DETECTION: Merging Fingers (Distance check)
            dist = get_distance(index_tip, middle_tip)
            if dist < 0.05:
                cv2.putText(img, "MERGED: Minimizing", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                pyautogui.hotkey('win', 'd')
                pyautogui.sleep(0.5) # Prevent rapid-fire triggering

            # 2. DETECTION: Swipe (Simplified by screen position)
            if index_tip.x < 0.2: # Hand moves to far left
                cv2.putText(img, "SWIPE LEFT: Switch App", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                pyautogui.hotkey('alt', 'tab')
                pyautogui.sleep(0.5)

            # Draw the hand landmarks on the screen
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Ghost-Hand Vision", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()