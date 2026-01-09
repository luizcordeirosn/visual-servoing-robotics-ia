import rclpy
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


class MoveRobotNode(Node):
    def __init__(self):
        super().__init__("move_robot_node")

        self._publisher = self.create_publisher(
            JointTrajectory, "/denso_joint_trajectory_controller/joint_trajectory", 10
        )

        # TODO vision_node
        # self.subscription = self.create_subscription(
        #     Float32MultiArray, "/vs_error", self.visual_error_callback, 10
        # )

        self._joint_names = [
            "joint_1",
            "joint_2",
            "joint_3",
            "joint_4",
            "joint_5",
            "joint_6",
        ]

        self.get_logger().info("MoveRobotNode has been started.")

        self.create_timer(1.0, self.visual_error_callback)

    def visual_error_callback(self):
        # TODO [delta_u, delta_v]
        # delta_u = msg.data[0]
        # delta_v = msg.data[1]

        # self.get_logger().info(
        #     f"Received error -> Delta U: {delta_u:.2f}, Delta V: {delta_v:.2f}"
        # )

        self.send_trajectory([-0.0656, 2.0743, -1.3782, -2.0, -0.6961, -0.0655])

    def send_trajectory(self, positions):
        msg = JointTrajectory()
        msg._joint_names = self._joint_names

        point = JointTrajectoryPoint()
        point.positions = positions
        point.time_from_start = Duration(sec=5, nanosec=0)

        msg.points.append(point)

        self._publisher.publish(msg)

        self.get_logger().info(f"Publishing trajectory to joints: {positions}")


def main(args=None):
    rclpy.init(args=args)

    node = MoveRobotNode()

    rclpy.spin(node)

    rclpy.shutdown()


if __name__ == "__main__":
    main()
