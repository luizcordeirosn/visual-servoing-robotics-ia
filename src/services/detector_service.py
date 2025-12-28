import os

from ultralytics import YOLO


class DetectorService:
    def __init__(self, model_path="weights", model_name="yolov8s.pt"):
        os.makedirs(model_path, exist_ok=True)
        model_path = os.path.join("weights", model_name)

        self.model = YOLO(model_name)

    def detect(self, frame):
        results = self.model(frame, conf=0.5, verbose=False)

        detections = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                center_x, center_y, _, _ = box.xywh[0].tolist()

                print(f"Class Name: {self.model.names[int(box.cls[0])]}")

                detections.append(
                    {
                        "class": int(box.cls[0]),
                        "name": self.model.names[int(box.cls[0])],
                        "bbox": [x1, y1, x2, y2],
                        "center": (center_x, center_y),
                        "confidence": float(box.conf[0]),
                    }
                )

        print("---")
        return detections
