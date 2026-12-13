from ultralytics import YOLO

model = YOLO("yolov8n.pt")   # téléchargé automatiquement au 1er lancement (~6 Mo)
print("Classes détectables :", list(model.names.items())[:5])