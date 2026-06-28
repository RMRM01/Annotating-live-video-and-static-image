import cv2
from ultralytics import YOLO

url = "multiclass_image.jpg"

model = YOLO("yolov8n.pt")

img = cv2.imread(url)

result = model(img)

for box in result[0].boxes:
    print(box.cls)
    print(box.conf)
    print(box.xyxy)
    print("Done with box")

anotate_frame = result[0].plot()
cv2.imshow("Image", anotate_frame)

cv2.waitKey(0)