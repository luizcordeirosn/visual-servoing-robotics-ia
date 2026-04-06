import os

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from ultralytics import YOLO

from visual_servoing_interfaces.msg import DetectedObject
from visual_servoing_interfaces.srv import DetectObjects


class DetectorServiceNode(Node):
    """
    ROS 2 service node for object detection using YOLO. Receives images via a service call,
    detects objects of a target class, and returns their bounding boxes and properties.
    Optionally visualizes detections using OpenCV.
    """

    def __init__(self):
        """
        Initialize the DetectorServiceNode, load YOLO model, set up parameters, and create the detection service.
        """
        super().__init__("detector_service")

        self.declare_parameter("target_class", "bottle")
        self._target_class = (
            self.get_parameter("target_class").get_parameter_value().string_value
        )

        self._img_test = None
        self._target_detection = []

        self._bridge = CvBridge()

        model_path = "weights"
        model_name = "yolov8s.pt"
        os.makedirs(model_path, exist_ok=True)

        self.model = YOLO(f"{model_path}/{model_name}")

        self._service = self.create_service(
            DetectObjects,
            "detect_objects",
            self.detect_callback,
        )

        self.get_logger().info("DetectorServiceNode has been started.")

    def detect_callback(self, request, response):
        """
        Service callback for object detection requests. Converts the ROS image to OpenCV,
        runs YOLO detection, filters by target class, fills the response, and visualizes results.
        """
        try:
            frame = self._bridge.imgmsg_to_cv2(request.image, desired_encoding="bgr8")
            edited_frame = frame.copy()

            results = self.model(frame, conf=0.5, verbose=False)

            for r in results:
                for box in r.boxes:
                    det = DetectedObject()

                    class_id = int(box.cls[0])
                    detection_name = self.model.names[class_id]

                    if detection_name != self._target_class:
                        continue

                    det.class_id = class_id
                    det.name = self.model.names[class_id]

                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    det.x1 = float(x1)
                    det.y1 = float(y1)
                    det.x2 = float(x2)
                    det.y2 = float(y2)

                    cx, cy, _, _ = box.xywh[0].tolist()
                    det.center_x = float(cx)
                    det.center_y = float(cy)

                    det.confidence = float(box.conf[0])

                    response.detections.append(det)

                    if self._target_detection == []:
                        self._target_detection = [x1, y1, x2, y2, cx, cy]
                        self.get_logger().info(
                            f"Target FIXED: {det.name} at ({det.center_x}, {det.center_y})"
                        )

                    cv2.circle(
                        edited_frame,
                        (
                            int(self._target_detection[4]),
                            int(self._target_detection[5]),
                        ),
                        5,
                        (255, 0, 0),
                        -1,
                    )
                    cv2.circle(edited_frame, (int(cx), int(cy)), 5, (0, 255, 0), -1)

                    cv2.rectangle(
                        edited_frame,
                        (
                            int(self._target_detection[0]),
                            int(self._target_detection[1]),
                        ),
                        (
                            int(self._target_detection[2]),
                            int(self._target_detection[3]),
                        ),
                        (255, 0, 0),
                        2,
                    )

                    cv2.rectangle(
                        edited_frame,
                        (int(x1), int(y1)),
                        (int(x2), int(y2)),
                        (0, 255, 0),
                        2,
                    )

            cv2.imshow("Current Frame", edited_frame)
            cv2.waitKey(1)

            self.get_logger().info(f"Returned {len(response.detections)} detections")

        except Exception as e:
            self.get_logger().error(f"Detection failed: {e}")

        return response


def main(args=None):
    """
    Main function to initialize and spin the DetectorServiceNode.
    """
    rclpy.init(args=args)
    node = DetectorServiceNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("DetectorServiceNode stopped by user.")
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
