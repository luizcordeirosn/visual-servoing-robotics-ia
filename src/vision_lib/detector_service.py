import os

from ultralytics import YOLO


class DetectorService:
    def __init__(self, model_path="weights", model_name="yolov8s-obb.pt"):
        os.makedirs(model_path, exist_ok=True)
        self.model = YOLO(f"{model_path}/{model_name}")

    def detect(self, frame):
        results = self.model(frame, conf=0.5, verbose=False)

        detections = []
        for r in results:
            for obb in r.boxes:
                x1, y1, x2, y2 = obb.xyxy[0].tolist()
                center_x, center_y, _, _ = obb.xywh[0].tolist()

                print(f"Class Name: {self.model.names[int(obb.cls[0])]}")

                detections.append(
                    {
                        "class": int(obb.cls[0]),
                        "name": self.model.names[int(obb.cls[0])],
                        "bbox": [x1, y1, x2, y2],
                        "center": (center_x, center_y),
                        # "rotation": rotation,
                        "confidence": float(obb.conf[0]),
                    }
                )

        print("---")
        return detections

    def detect_obb(self, frame):
        results = self.model(frame, conf=0.5, verbose=False)

        detections = []
        for r in results:
            for obb in r.obb:
                x1, y1, x2, y2 = obb.xyxy[0].tolist()
                center_x, center_y, _, _, rotation = obb.xywhr[0].tolist()

                print(f"Class Name: {self.model.names[int(obb.cls[0])]}")

                detections.append(
                    {
                        "class": int(obb.cls[0]),
                        "name": self.model.names[int(obb.cls[0])],
                        "bbox": [x1, y1, x2, y2],
                        "center": (center_x, center_y),
                        "rotation": rotation,
                        "confidence": float(obb.conf[0]),
                    }
                )

        print("---")
        return detections
