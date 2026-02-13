import os

from ultralytics import YOLO
from ultralytics.data.converter import yolo_bbox2segment


def main():
    data_yaml = "data/coco.yaml"
    model = YOLO("yolov8s-obb.pt")

    model.train(
        data=data_yaml,
        projects="visual-servoing-obb",
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        workers=2,
        save=True,
        pretrained=True,
        optimizer="Adam",
        verbose=True,
    )

    print("Training completed!")
    print(
        f"Best model saved at: {os.path.join('VS_Robotics', 'coco_obb_train', 'weights', 'best.pt')}"
    )


if __name__ == "__main__":
    main()
