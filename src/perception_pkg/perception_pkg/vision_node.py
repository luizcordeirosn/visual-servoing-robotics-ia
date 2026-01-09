import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image

from visual_servoing_interfaces.srv import DetectObjects


class VisionNode(Node):
    def __init__(self):
        super().__init__("vision_node")

        self._subscription = self.create_subscription(
            Image,
            "/basic_camera",
            self.image_callback,
            10,
        )

        self._client = self.create_client(
            DetectObjects,
            "detect_objects",
        )

        self.get_logger().info("VisionNode has been started.")

    def image_callback(self, msg):
        while not self._client.wait_for_service(timeout_sec=1.0):
            self.get_logger().warn("Waiting for detect_objects service...")

        if not self._client.service_is_ready():
            return

        request = DetectObjects.Request()
        request.image = msg

        future = self._client.call_async(request)
        future.add_done_callback(self.handle_detection_response)

    def handle_detection_response(self, future):
        try:
            response = future.result()

            self.get_logger().info(f"Received {len(response.detections)} detections")

            for det in response.detections:
                self.get_logger().info(
                    f"{det.name} "
                    f"({det.confidence:.2f}) "
                    f"center=({det.center_x:.1f}, {det.center_y:.1f})"
                )

        except Exception as e:
            self.get_logger().error(f"Service call failed: {e}")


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
