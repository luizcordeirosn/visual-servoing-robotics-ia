import os

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from ultralytics import YOLO

from visual_servoing_interfaces.msg import DetectedObject
from visual_servoing_interfaces.srv import DetectObjects


class DetectorServiceNode(Node):
    def __init__(self):
        super().__init__("detector_service")

        self._img_test = None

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
        try:
            frame = self._bridge.imgmsg_to_cv2(request.image, desired_encoding="bgr8")

            # if self._img_test is None:
            #     self._img_test = cv2.imread("assets/image.jpeg")
            #     img_test = cv2.imread("assets/image.jpeg")
            # else:
            #     img_test = cv2.imread("assets/current_image.jpeg")

            results = self.model(frame, conf=0.5, verbose=False)

            cv2.imshow("Current Frame", frame)
            cv2.waitKey(1)

            for r in results:
                for box in r.boxes:
                    det = DetectedObject()

                    class_id = int(box.cls[0])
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

            self.get_logger().info(f"Returned {len(response.detections)} detections")

        except Exception as e:
            self.get_logger().error(f"Detection failed: {e}")

        return response


def main(args=None):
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
