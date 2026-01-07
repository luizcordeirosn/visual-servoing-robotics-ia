import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


class VisionNode(Node):
    def __init__(self):
        super().__init__("vision_node")

        self._subscription = self.create_subscription(
            Image, "/basic_camera", self.image_callback, 10
        )

        self._bridge = CvBridge()

        self.get_logger().info(
            "VisionNode has been started. Subscribed to /basic_camera"
        )

    def image_callback(self, msg):
        try:
            cv_image = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

            height, width, _ = cv_image.shape
            self.get_logger().info(f"Received image: {width}x{height}", once=True)

            cv2.imshow("Camera View", cv_image)
            cv2.waitKey(1)

        except Exception as e:
            self.get_logger().error(f"Failed to convert image: {str(e)}")


def main(args=None):
    rclpy.init(args=args)
    node = VisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("VisionNode stopped by user.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
