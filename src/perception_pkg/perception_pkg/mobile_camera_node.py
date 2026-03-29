import asyncio
import subprocess

import av
import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image


class MobileCameraNode(Node):
    """
    ROS 2 node responsible for capturing video from an Android camera using scrcpy/ADB,
    decoding the stream, and publishing images to the /camera/image_raw topic.
    """

    def __init__(self):
        """
        Initialize the node, parameters, publisher, bridge, and set up the timer to start streaming.
        """
        super().__init__("mobile_camera_node")

        self.declare_parameter(
            "device_uri", "adb-0078763004-yOdXLb._adb-tls-connect._tcp"
        )
        self._device_uri = (
            self.get_parameter("device_uri").get_parameter_value().string_value
        )

        self.cb_group = ReentrantCallbackGroup()
        self.publisher_ = self.create_publisher(Image, "/camera/image_raw", 10)
        self.bridge = CvBridge()
        self._port = 27183
        self._jar_path = "assets/scrcpy-server.jar"

        self.create_timer(1.0, self.start_streaming, callback_group=self.cb_group)
        self._started = False

    def start_streaming(self):
        """
        Starts the streaming loop if it hasn't started yet.
        Runs the stream_manager using asyncio.
        """
        if not self._started:
            self._started = True
            try:
                self.get_logger().info("Starting streaming engine (Asyncio + PyAV)...")
                asyncio.run(self.stream_manager())
            except Exception as e:
                self.get_logger().error(f"Loop failure: {e}")

    async def setup_scrcpy(self):
        """
        Prepares the Android device for streaming:
        - Removes old ADB port forwards
        - Uploads scrcpy-server.jar
        - Sets up port forwarding
        - Starts the scrcpy server on the device
        """
        self.get_logger().info(f"Preparing connection to: {self._device_uri}")
        adb_bin = "adb"

        subprocess.run(
            [adb_bin, "-s", self._device_uri, "forward", "--remove-all"],
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                adb_bin,
                "-s",
                self._device_uri,
                "push",
                self._jar_path,
                "/data/local/tmp/scrcpy-server.jar",
            ]
        )
        subprocess.run(
            [
                adb_bin,
                "-s",
                self._device_uri,
                "forward",
                f"tcp:{self._port}",
                "localabstract:scrcpy",
            ]
        )

        command = (
            f"{adb_bin} -s {self._device_uri} shell CLASSPATH=/data/local/tmp/scrcpy-server.jar "
            "app_process / com.genymobile.scrcpy.Server 3.2 "
            "video_source=camera "
            "video=true audio=false "
            "control=false cleanup=false tunnel_forward=true "
            "max_size=640 max_fps=30 "
            "send_dummy_byte=true send_frame_meta=false "
            "camera_id=0 "
            "camera_facing=back"
        )
        await asyncio.create_subprocess_shell(
            command, stdout=asyncio.subprocess.DEVNULL
        )
        await asyncio.sleep(2.5)

    async def stream_manager(self):
        """
        Manages the TCP connection with scrcpy, decodes the H264 video stream,
        converts it to OpenCV images, and publishes to the ROS topic.
        """
        await self.setup_scrcpy()
        await asyncio.sleep(1.0)

        writer = None
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", self._port)

            await reader.readexactly(1)
            await reader.readexactly(64)
            self.get_logger().info("Connected! Decoding stream...")

            codec = av.codec.CodecContext.create("h264", "r")

            while rclpy.ok():
                data = await reader.read(65536)
                if not data:
                    break

                packets = codec.parse(data)

                for packet in packets:
                    frames = codec.decode(packet)

                    for frame in frames:
                        try:
                            yuv_ndarray = frame.to_ndarray()

                            img_bgr = cv2.cvtColor(yuv_ndarray, cv2.COLOR_YUV2BGR_I420)

                            msg = self.bridge.cv2_to_imgmsg(img_bgr, encoding="bgr8")
                            msg.header.stamp = self.get_clock().now().to_msg()
                            msg.header.frame_id = "camera_link_optical"

                            self.publisher_.publish(msg)
                            self.get_logger().info(
                                "--- FRAME PUBLISHED TO TOPIC ---",
                                throttle_duration_sec=2.0,
                            )

                        except Exception as e:
                            self.get_logger().error(f"OpenCV conversion error: {e}")
                await asyncio.sleep(0.001)

        except Exception as e:
            self.get_logger().error(f"Streaming error: {e}")
        finally:
            if writer:
                writer.close()
                await writer.wait_closed()
            self.cleanup_adb()

    def cleanup_adb(self):
        """
        Removes the ADB port forwarding when streaming is finished.
        """
        self.get_logger().info("Closing ADB tunnel...")
        subprocess.run(
            ["adb", "-s", self._device_uri, "forward", "--remove", f"tcp:{self._port}"],
            stderr=subprocess.DEVNULL,
        )


def main(args=None):
    """
    Main function to initialize and run the MobileCameraNode with a multi-threaded executor.
    """
    rclpy.init(args=args)
    mobile_camera_node = MobileCameraNode()
    executor = MultiThreadedExecutor()
    executor.add_node(mobile_camera_node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        mobile_camera_node.get_logger().info("MobileCameraNode interrupted by user.")
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
