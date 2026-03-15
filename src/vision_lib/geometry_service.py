import cv2
import numpy as np


class GeometryService:
    def __init__(self, h_matrix=None):
        self.H = h_matrix

    def update_homography(self, img_ref, current_img):
        orb = cv2.ORB_create(1000)
        kp1, des1 = orb.detectAndCompute(img_ref, None)
        kp2, des2 = orb.detectAndCompute(current_img, None)

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des1, des2)

        src_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)

        self.H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        return self.H

    def compute_error(self, current_point_B, desired_point_A):
        if self.H is None:
            return None

        p = np.array([[current_point_B]], dtype="float32")
        projected_p = cv2.perspectiveTransform(p, self.H)[0][0]

        error_x = projected_p[0] - desired_point_A[0]
        error_y = projected_p[1] - desired_point_A[1]

        return (error_x, error_y), projected_p

    def get_obb_from_yolo(self, line):
        parts = list(map(float, line.strip().split()))
        if len(parts) < 3:
            return None

        class_id = int(parts[0])
        poly_points = np.array(parts[1:]).reshape(-1, 2).astype(np.float32)

        rect = cv2.minAreaRect(poly_points)
        box = cv2.boxPoints(rect)

        box = np.clip(box, 0, 1)

        flat_coords = box.flatten()

        return f"{class_id} " + " ".join([f"{c:.6f}" for c in flat_coords])

    def save_log(self, log_file, error_u, error_v):
        with open(log_file, "a") as f:
            f.write(
                f"{self.get_clock().now().to_msg().sec} {error_u:.2f} {error_v:.2f}\n"
            )

    def read_log(self, log_file):
        errors = []
        with open(log_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 4:
                    timestamp, error_u, error_v, error_depth = parts
                    errors.append(
                        (
                            float(timestamp),
                            float(error_u),
                            float(error_v),
                            float(error_depth),
                        )
                    )
        return errors
