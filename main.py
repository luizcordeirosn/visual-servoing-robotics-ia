from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# visual-servoing library imports
from src.vision_lib.detector_service import DetectorService
from src.vision_lib.geometry_service import GeometryService


def bbox_to_4_corners(bbox):
    x1, y1, x2, y2 = bbox
    return [
        [x1, y1],  # Top-left
        [x2, y1],  # Top-right
        [x2, y2],  # Bottom-right
        [x1, y2],  # Bottom-left
    ]


def run_ransac_visualization():
    print("Starting RANSAC Visualization...")
    detector = DetectorService(model_name="yolov8s.pt")
    geometry = GeometryService()

    img_ref = cv2.imread("assets/target_image_2.jpg")
    img_curr = cv2.imread("assets/current_image_2.jpg")

    if img_ref is None or img_curr is None:
        print("Error: Images not found.")
        return

    res_ref = detector.detect(img_ref)
    res_curr = detector.detect(img_curr)

    if not res_ref or not res_curr:
        print("Error: Target not detected in one or both images.")
        return

    ref_box = res_ref[0]["bbox"]
    curr_box = res_curr[0]["bbox"]

    ref_corners = bbox_to_4_corners(ref_box)
    curr_corners = bbox_to_4_corners(curr_box)

    H = geometry.update_homography_from_bboxes(ref_corners, curr_corners)

    if H is not None:
        h1, w1 = img_ref.shape[:2]
        h2, w2 = img_curr.shape[:2]
        divider_width = 4
        canvas_w = w1 + w2 + divider_width
        canvas_h = max(h1, h2)

        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        canvas[:h1, :w1] = img_ref
        off_x = w1 + divider_width
        canvas[:h2, off_x:] = img_curr

        cv2.rectangle(
            canvas,
            (int(ref_box[0]), int(ref_box[1])),
            (int(ref_box[2]), int(ref_box[3])),
            (255, 0, 0),
            2,
        )
        cv2.rectangle(
            canvas,
            (int(curr_box[0] + off_x), int(curr_box[1])),
            (int(curr_box[2] + off_x), int(curr_box[3])),
            (0, 255, 0),
            2,
        )

        for i in range(4):
            pt_ref = (int(ref_corners[i][0]), int(ref_corners[i][1]))
            pt_curr = (int(curr_corners[i][0] + off_x), int(curr_corners[i][1]))
            cv2.line(canvas, pt_ref, pt_curr, (0, 0, 255), 1)

        cv2.imshow("RANSAC Visualization", canvas)
        cv2.imwrite("assets/ransac-visualization.jpg", canvas)
        cv2.waitKey(0)

    cv2.destroyAllWindows()


def process_labels(label_path):
    geometry = GeometryService()
    path = Path(label_path)
    if not path.exists():
        print(f"Warning: Label path {label_path} does not exist.")
        return

    txt_files = list(path.glob("*.txt"))
    for txt_file in txt_files:
        with open(txt_file, "r") as f:
            lines = f.readlines()

        new_lines = [
            geometry.get_obb_from_yolo(line)
            for line in lines
            if geometry.get_obb_from_yolo(line)
        ]

        with open(txt_file, "w") as f:
            f.write("\n".join(new_lines))


def run_label_conversion():
    print("Starting COCO to OBB Label Conversion...")
    base_path = Path("coco")
    folders_to_process = ["labels/train2017", "labels/val2017"]

    for folder in folders_to_process:
        process_labels(base_path / folder)
    print("Label conversion completed successfully!")


def run_yolo_training():
    print("Starting YOLO OBB Training...")
    model = YOLO("yolov8s-obb.pt")
    model.train(
        data="data/coco.yaml",
        project="visual-servoing-obb",
        epochs=10,
        imgsz=640,
        batch=16,
        device=0,
        optimizer="Adam",
        verbose=True,
    )
    print("Training process finished!")


def main():
    # To run specific tasks, uncomment the lines below:

    # run_label_conversion()

    # run_yolo_training()

    run_ransac_visualization()


if __name__ == "__main__":
    main()
