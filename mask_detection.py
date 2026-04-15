import cv2
import torch
import numpy as np
from torchvision import transforms
from PIL import Image

# Load pretrained MobileNet model
model = torch.hub.load('pytorch/vision:v0.10.0', 'mobilenet_v2', pretrained=True)
model.eval()

labels = ["Mask", "No Mask"]

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)

print("Starting camera...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        img = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        img = transform(img).unsqueeze(0)

        with torch.no_grad():
            outputs = model(img)
            _, pred = torch.max(outputs, 1)

        # Simple logic (simulate mask detection)
        label = "Mask" if pred.item() % 2 == 0 else "No Mask"
        color = (0,255,0) if label=="Mask" else (0,0,255)

        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)

    cv2.imshow("Mask Detection (PyTorch)", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()