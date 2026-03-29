from functools import partial

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

from visual_servoing_interfaces.msg import VisualServoingTarget
from visual_servoing_interfaces.srv import DetectObjects


class VisionNode(Node):
    """
    ROS 2 node for visual servoing. Subscribes to an image topic, sends images to an object detection service,
    and publishes the detected target's position and bounding box for use in visual servoing control.
    """

    def __init__(self):
        """
        Initialize the VisionNode, set up parameters, subscriptions, service client, and publisher.
        """
        super().__init__("vision_node")

        self._target_image = None
        self._bounding_box_target_image = None
        self._desired_point = None

        self.declare_parameter("image_topic", "/basic_camera")
        target_topic = (
            self.get_parameter("image_topic").get_parameter_value().string_value
        )

        # /basic_camera or /camera/image_raw
        self._subscription = self.create_subscription(
            Image,
            target_topic,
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
        """
        Callback for incoming images. Waits for the object detection service, sends the image,
        and registers a callback for the detection response.
        """
        while not self._client.wait_for_service(timeout_sec=1.0):
            self.get_logger().warn("Waiting for detect_objects service...")

        if not self._client.service_is_ready():
            return

        request = DetectObjects.Request()
        request.image = msg

        future = self._client.call_async(request)
        future.add_done_callback(
            partial(self.handle_detection_response, request=request)
        )

    def handle_detection_response(self, future, request):
        """
        Handles the response from the object detection service. If a target is detected with high confidence,
        fixes the target and desired point. Publishes the current and desired target positions for servoing.
        """
        try:
            response = future.result()
            if not response.detections:
                return

            det = max(response.detections, key=lambda x: x.confidence)

            if self._target_image is None and det.confidence > 0.7:
                self._target_image = request.image
                self._desired_point = (det.center_x, det.center_y)
                self._bounding_box_target_image = (det.x1, det.y1, det.x2, det.y2)
                self.get_logger().info(f"Target FIXED at {self._desired_point}")
                return

            if self._target_image is not None:
                msg = VisualServoingTarget()

                msg.desired_x1 = self._bounding_box_target_image[0]
                msg.desired_y1 = self._bounding_box_target_image[1]
                msg.desired_x2 = self._bounding_box_target_image[2]
                msg.desired_y2 = self._bounding_box_target_image[3]

                msg.current_x1 = det.x1
                msg.current_y1 = det.y1
                msg.current_x2 = det.x2
                msg.current_y2 = det.y2

                msg.desired_cx = self._desired_point[0]
                msg.desired_cy = self._desired_point[1]
                msg.current_cx = det.center_x
                msg.current_cy = det.center_y

                self._publisher.publish(msg)

        except Exception as e:
            self.get_logger().error(f"Service call failed: {e}")


def main(args=None):
    """
    Main function to initialize and spin the VisionNode.
    """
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
