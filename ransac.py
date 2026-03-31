import cv2
import numpy as np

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


def main():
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
        print("Error: Target not detected in one of the images.")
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

        canvas[:, w1 : w1 + divider_width] = (0, 0, 0)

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
            cv2.circle(canvas, pt_ref, 3, (0, 0, 255), -1)
            cv2.circle(canvas, pt_curr, 3, (0, 0, 255), -1)

        cv2.imshow("RANSAC Visualization", canvas)
        cv2.imwrite("assets/ransac-visualization.jpg", canvas)
        cv2.waitKey(0)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
