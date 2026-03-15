import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


class MobileCameraNode(Node):
    def __init__(self):
        super().__init__("mobile_camera_node")

        self.declare_parameter("mobile_ip", "192.168.0.224:8080")
        mobile_ip = self.get_parameter("mobile_ip").get_parameter_value().string_value

        self.stream_url = f"http://{mobile_ip}/video"

        self.publisher_ = self.create_publisher(Image, "/camera/image_raw", 10)
        self.bridge = CvBridge()

        self.cap = cv2.VideoCapture(self.stream_url)

        if not self.cap.isOpened():
            self.get_logger().error(f"ERROR: Could not connect to {self.stream_url}")
        else:
            self.get_logger().info(
                f"Successfully connected to IP Webcam at: {mobile_ip}"
            )

        self.timer = self.create_timer(1.0 / 30.0, self.publish_frame)

    def publish_frame(self):
        ret, frame = self.cap.read()
        if ret:
            msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = "camera_link_optical"
            self.publisher_.publish(msg)
        else:
            self.get_logger().warn("Warning: Failed to receive frame from stream.")


def main(args=None):
    rclpy.init(args=args)
    mobile_camera = MobileCameraNode()

    try:
        rclpy.spin(mobile_camera)
    except KeyboardInterrupt:
        mobile_camera.get_logger().info("HomographyNode interrupted by user.")
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
