from ultralytics import YOLO
model = YOLO('yolov8n.pt')
vehicle_classes =[2, 3, 5, 7]
results = model('src/original.jpg', classes=vehicle_classes)
# for result in results:
#     print(result.boxes)   # shows detections
#     result.show() 
for result in results:
    names = result.names
    boxes = result.boxes

    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = names[cls_id]

        print(f'Deteced: {label} | Condifence :{conf:.2f}')
    result.show()