import cv2
import numpy as np


video_path = r"C:\Users\DELL\PythonProjects\ShadowRemoval\shadow2.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Cannot open video file")
    exit()


scale_percent = 50
frame_width = int(cap.get(3) * scale_percent / 100)
frame_height = int(cap.get(4) * scale_percent / 100)



def remove_shadow(frame):

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)


    _, _, v = cv2.split(hsv)

   
    shadow_mask = cv2.adaptiveThreshold(v, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, -10)

  
    shadow_mask = cv2.bitwise_not(shadow_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_CLOSE, kernel)

   
    result = cv2.inpaint(frame, shadow_mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)

    return result


while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break


    frame_resized = cv2.resize(frame, (frame_width, frame_height))

   
    processed_frame = remove_shadow(frame_resized)

    cv2.imshow("Original Video", frame_resized)
    cv2.imshow("Shadow Removed", processed_frame)

    if cv2.waitKey(30) & 0xFF == ord('q'):  
        break

cap.release()
cv2.destroyAllWindows()
