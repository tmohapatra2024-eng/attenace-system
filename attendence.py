import cv2
import numpy as np
import joblib
import mysql.connector
import mediapipe as mp
from datetime import datetime
import time

# ==========================
# MYSQL CONNECTION
# ==========================
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="Trupti@123",
    database="attendance_db"
)
cursor = db.cursor()

# ==========================
# LOAD MODEL
# ==========================
model = joblib.load("face_model.pkl")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ==========================
# MEDIAPIPE HANDS
# ==========================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# ==========================
# COOLDOWN TRACKING
# ==========================
# Prevents database spamming by tracking the last time an action occurred
last_action_time = 0
COOLDOWN_SECONDS = 4  # Time to wait before allowing another gesture action
current_status_msg = ""
status_display_expiry = 0

# ==========================
# ENTRY FUNCTION
# ==========================
def mark_entry(name):
    cursor.execute("""
        SELECT id 
        FROM attendance 
        WHERE student_name=%s 
        AND DATE(entry_time)=CURDATE() 
        AND exit_time IS NULL
    """, (name,))
    
    already = cursor.fetchone()
    if already:
        return "ALREADY_IN"

    now = datetime.now()
    cursor.execute("""
        INSERT INTO attendance (student_name, entry_time) 
        VALUES (%s, %s)
    """, (name, now))
    db.commit()
    
    print(f"{name} ENTRY MARKED")
    return "ENTRY_SUCCESS"

# ==========================
# EXIT FUNCTION
# ==========================
def mark_exit(name):
    cursor.execute("""
        SELECT id, entry_time 
        FROM attendance 
        WHERE student_name=%s 
        AND exit_time IS NULL 
        ORDER BY id DESC 
        LIMIT 1
    """, (name,))
    
    row = cursor.fetchone()
    if not row:
        return "NO_ENTRY"

    attendance_id = row[0]
    entry_time = row[1]
    now = datetime.now()

    # FIX: divided by 3600 to get true hours (total_seconds / 60 / 60)
    hours = (now - entry_time).total_seconds() / 60

    if hours < 1.0:
        remaining = 1.0 - hours
        print(f"{name} cannot leave yet. Remaining: {remaining:.2f} hrs")
        return "NOT_ALLOWED"

    cursor.execute("""
        UPDATE attendance 
        SET exit_time=%s, total_hours=%s 
        WHERE id=%s
    """, (now, hours, attendance_id))
    db.commit()
    
    print(f"{name} EXIT MARKED")
    return "EXIT_SUCCESS"

# ==========================
# GESTURE UTILITIES
# ==========================
def hand_raised(hand_landmarks):
    index_tip = hand_landmarks.landmark[8]
    index_pip = hand_landmarks.landmark[6]
    return index_tip.y < index_pip.y

def thumbs_up(hand_landmarks):
    thumb_tip = hand_landmarks.landmark[4]
    thumb_ip = hand_landmarks.landmark[3]
    index_tip = hand_landmarks.landmark[8]
    
    # Thumb pointing up, and index finger lowered down
    return thumb_tip.y < thumb_ip.y and index_tip.y > thumb_tip.y

# ==========================
# CAMERA LOOP
# ==========================
cap = cv2.VideoCapture(0)
print("Press Q to Exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    detected_name = "Unknown"

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (100, 100))
        sample = face.flatten().reshape(1, -1)

        try:
            dist, ind = model.kneighbors(sample, n_neighbors=1)
            distance = dist[0][0]

            if distance > 4000:
                detected_name = "Unknown"
                color = (0, 0, 255)
            else:
                detected_name = model.predict(sample)[0]
                color = (0, 255, 0)
        except:
            detected_name = "Unknown"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, detected_name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # Process hand gestures
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    current_time = time.time()

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

            # Only trigger action if name is known and cooldown has passed
            if detected_name != "Unknown" and (current_time - last_action_time > COOLDOWN_SECONDS):
                
                if hand_raised(handLms):
                    status = mark_entry(detected_name)
                    last_action_time = current_time
                    status_display_expiry = current_time + 3 # Keep UI text for 3 seconds
                    
                    if status == "ENTRY_SUCCESS":
                        current_status_msg = "ENTRY MARKED"
                    elif status == "ALREADY_IN":
                        current_status_msg = "ALREADY MARKED IN"

                elif thumbs_up(handLms):
                    status = mark_exit(detected_name)
                    last_action_time = current_time
                    status_display_expiry = current_time + 3
                    
                    if status == "EXIT_SUCCESS":
                        current_status_msg = "EXIT MARKED"
                    elif status == "NOT_ALLOWED":
                        current_status_msg = "EXIT DENIED: < 1 HR"
                    elif status == "NO_ENTRY":
                        current_status_msg = "NO ACTIVE ENTRY FOUND"

    # Persistent UI text drawing logic (doesn't instantly disappear)
    if current_time < status_display_expiry:
        if "MARKED" in current_status_msg:
            bg_color = (0, 255, 0) # Green for success
            text_color = (0, 0, 0)
        else:
            bg_color = (0, 0, 255) # Red for errors/warnings
            text_color = (255, 255, 255)

        cv2.rectangle(frame, (20, 20), (480, 90), bg_color, -1)
        cv2.putText(frame, current_status_msg, (35, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2)

    cv2.imshow("Smart Attendance", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
cursor.close()
db.close()