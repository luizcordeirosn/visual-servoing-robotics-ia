from functools import partial

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

from visual_servoing_interfaces.msg import VisualServoingTarget
from visual_servoing_interfaces.srv import DetectObjects


class VisionNode(Node):
    def __init__(self):
        super().__init__("vision_node")

        self._target_image = None
        self._desired_point = None

        self._subscription = self.create_subscription(
            Image,
            "/basic_camera",
            self.image_callback,
            1,
        )

        self._client = self.create_client(
            DetectObjects,
            "detect_objects",
        )

        self._publisher = self.create_publisher(VisualServoingTarget, "/vs_target", 1)

        self.get_logger().info("VisionNode has been started.")

    def image_callback(self, msg):
        while not self._client.wait_for_service(timeout_sec=1.0):
            self.get_logger().warn("Waiting for detect_objects service...")

        if not self._client.service_is_ready():
            return

        if self._target_image is None:
            self._target_image = msg
            self.get_logger().info("Target image set for detection.")

        request = DetectObjects.Request()
        request.image = msg

        future = self._client.call_async(request)
        future.add_done_callback(
            partial(self.handle_detection_response, request=request)
        )

    def handle_detection_response(self, future, request):
        try:
            response = future.result()

            self.get_logger().info(f"Received {len(response.detections)} detections")

            for det in response.detections:
                self.get_logger().info(
                    f"{det.name} "
                    f"({det.confidence:.2f}) "
                    f"center=({det.center_x:.1f}, {det.center_y:.1f})"
                )

            if self._desired_point is None:
                self._desired_point = (det.center_x, det.center_y)
            else:
                current_point = (det.center_x, det.center_y)
                self.get_logger().info(
                    f"Current Point: {current_point}, Desired Point: {self._desired_point}"
                )

                msg = VisualServoingTarget()
                msg.image_ref = self._target_image
                msg.image_current = request.image
                msg.desired_x = self._desired_point[0]
                msg.desired_y = self._desired_point[1]
                msg.current_x = det.center_x
                msg.current_y = det.center_y

                self._publisher.publish(msg)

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
