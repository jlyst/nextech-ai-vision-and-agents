from ultralytics import YOLO

# Load a pretrained YOLO26 model
model = YOLO("yolo26n.pt")

# Perform detection on an image
results = model("bus.jpg")
results[0].show()
