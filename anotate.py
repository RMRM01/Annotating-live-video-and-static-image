import cv2
from ultralytics import YOLO

# Phone camera stream URL
url_ip_webcam = "http://192.168.0.159:8080/video"
url_Droid_cam = "http://192.168.0.159:4747/video"
url_video_local = "SampleVid.mp4"

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(url_Droid_cam)

if not cap.isOpened():
    print("Cannot open stream")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame")
        break
    
    results = model(frame)

    anotate_frame = results[0].plot()
    cv2.imshow("Camera", anotate_frame)

    if cv2.waitKey(1) == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()