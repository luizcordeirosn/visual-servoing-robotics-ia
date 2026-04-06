import cv2
import numpy as np
import rclpy
from rclpy.node import Node

from visual_servoing_interfaces.msg import VisualError, VisualServoingTarget


class HomographyNode(Node):
    """
    ROS 2 node for computing homography and visual error for visual servoing.
    Subscribes to target bounding box and centroid data, computes the homography matrix
    between desired and current bounding boxes, and publishes the visual error (u, v, depth).
    """

    def __init__(self):
        """
        Initialize the HomographyNode, set up subscriptions and publishers.
        """
        super().__init__("homography_node")

        self._H = None

        self._subscriber = self.create_subscription(
            VisualServoingTarget, "/vs_target", self.compute_callback, 1
        )

        self._publisher = self.create_publisher(VisualError, "/vs_error", 1)

    def compute_callback(self, msg):
        """
        Callback for incoming VisualServoingTarget messages.
        Computes the homography and visual error, then publishes the error message.
        """

        desired_pts = np.float32(
            [
                [msg.desired_x1, msg.desired_y1],
                [msg.desired_x2, msg.desired_y1],
                [msg.desired_x2, msg.desired_y2],
                [msg.desired_x1, msg.desired_y2],
            ]
        ).reshape(-1, 1, 2)

        current_pts = np.float32(
            [
                [msg.current_x1, msg.current_y1],
                [msg.current_x2, msg.current_y1],
                [msg.current_x2, msg.current_y2],
                [msg.current_x1, msg.current_y2],
            ]
        ).reshape(-1, 1, 2)

        desired_pt = (msg.desired_cx, msg.desired_cy)
        current_pt = (msg.current_cx, msg.current_cy)

        self.update_homography(desired_pts, current_pts)

        if self._H is not None:
            res = self.compute_error(current_pt, desired_pt, current_pts, desired_pts)
            if res:
                (error_x, error_y, error_depth), projected_p = res
                error_msg = VisualError()
                error_msg.error_u = float(error_x)
                error_msg.error_v = float(error_y)
                error_msg.error_depth = float(error_depth)
                error_msg.projected_x = float(projected_p[0])
                error_msg.projected_y = float(projected_p[1])

                self._publisher.publish(error_msg)

    def update_homography(self, desired_bounding_box, current_bounding_box):
        """
        Computes the homography matrix between the desired and current bounding boxes using RANSAC.
        Returns the homography matrix if valid, otherwise None.
        """

        self._H, mask = cv2.findHomography(
            desired_bounding_box, current_bounding_box, cv2.RANSAC, 5.0
        )

        if self._H is not None:
            inliers = np.sum(mask)
            if inliers < 4:
                self.get_logger().warn(
                    "Homography rejected by RANSAC (insufficient inliers)."
                )
                self._H = None

        return self._H

    def compute_error(self, current_point_B, desired_point_A, current_pts, desired_pts):
        """
        Computes the visual error (u, v, depth) between the projected current point and the desired point.
        Returns the error values and the projected point.
        """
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

        current_area = cv2.contourArea(current_pts)
        desired_area = cv2.contourArea(desired_pts)

        error_depth = current_area - desired_area

        error_depth = np.sqrt(current_area / desired_area) - 1.0

        return (error_x, error_y, error_depth), projected_p


def main(args=None):
    """
    Main function to initialize and spin the HomographyNode.
    """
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
