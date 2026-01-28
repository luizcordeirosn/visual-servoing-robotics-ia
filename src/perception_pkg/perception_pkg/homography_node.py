import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node

from visual_servoing_interfaces.msg import VisualError, VisualServoingTarget


class HomographyNode(Node):
    def __init__(self):
        super().__init__("homography_node")

        self.bridge = CvBridge()

        self._subscriber = self.create_subscription(
            VisualServoingTarget, "/vs_target", self.compute_callback, 1
        )
        self._publisher = self.create_publisher(VisualError, "/vs_error", 1)

    def compute_callback(self, msg):
        img_ref = self.bridge.imgmsg_to_cv2(msg.image_ref, desired_encoding="bgr8")
        img_cur = self.bridge.imgmsg_to_cv2(msg.image_current, desired_encoding="bgr8")

        desired_pt = (msg.desired_x, msg.desired_y)
        current_pt = (msg.current_x, msg.current_y)

        self.update_homography(img_ref, img_cur)

        if self._H is not None:
            res = self.compute_error(current_pt, desired_pt)
            if res:
                (error_x, error_y), projected_p = res
                error_msg = VisualError()
                error_msg.error_u = float(error_x)
                error_msg.error_v = float(error_y)
                error_msg.projected_x = float(projected_p[0])
                error_msg.projected_y = float(projected_p[1])

                self._publisher.publish(error_msg)

    def update_homography(self, img_ref, current_img):
        orb = cv2.ORB_create(nfeatures=1000)

        # img_ref = cv2.imread("assets/image.jpeg")
        # current_img = cv2.imread("assets/current_image.jpeg")

        kp1, des1 = orb.detectAndCompute(img_ref, None)
        kp2, des2 = orb.detectAndCompute(current_img, None)

        self.get_logger().info(
            f"Keypoints in ref image: {len(kp1)}, current image: {len(kp2)}"
        )
        self.get_logger().info(
            f"Descriptors in ref image: {des1 is not None}, current image: {des2 is not None}"
        )

        if des1 is None or des2 is None:
            self.get_logger().warn("Descriptors not found in one of the images.")
            self._H = None
            return None

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des1, des2)

        if len(matches) < 4:
            self.get_logger().warn(f"Matches insufficient: {len(matches)}")
            self._H = None
            return None

        src_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)

        self._H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        return self._H

    def compute_error(self, current_point_B, desired_point_A):
        self.get_logger().info(
            f"Current_point_B: {current_point_B}, Desired_point_A: {desired_point_A}"
        )
        if self._H is None:
            return None

        p = np.array([[current_point_B]], dtype="float32")
        projected_p = cv2.perspectiveTransform(p, self._H)[0][0]

        self.get_logger().info(
            f"Projected P: {projected_p}, Desired A: {desired_point_A}"
        )

        error_x = projected_p[0] - desired_point_A[0]
        error_y = projected_p[1] - desired_point_A[1]

        return (error_x, error_y), projected_p


def main(args=None):
    rclpy.init(args=args)
    homograpy = HomographyNode()

    try:
        rclpy.spin(homograpy)
    except KeyboardInterrupt:
        homograpy.get_logger().info("HomographyNode interrupted by user.")
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
