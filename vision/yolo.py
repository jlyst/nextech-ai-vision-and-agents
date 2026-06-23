from ultralytics import YOLO

# Load a pretrained YOLO26 model
model = YOLO("vision/yolo26n.pt")

# Perform detection on an image
results = model("bus.jpg")
results[0].save(filename="vision/result.jpg")
