import rclpy
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from visual_servoing_interfaces.msg import VisualError


class MoveRobotNode(Node):
    def __init__(self):
        super().__init__("move_robot_node")

        self._joint_trajectory_publisher = self.create_publisher(
            JointTrajectory, "/denso_joint_trajectory_controller/joint_trajectory", 1
        )

        self._subscriber = self.create_subscription(
            VisualError, "/vs_error", self.visual_error_callback, 1
        )

        self._joint_state_subscriber = self.create_subscription(
            JointState, "/joint_states", self.joint_state_callback, 1
        )

        self._joint_names = [
            "joint_1",
            "joint_2",
            "joint_3",
            "joint_4",
            "joint_5",
            "joint_6",
        ]
        self._current_positions = [0.0] * 6
        self._got_initial_pose = False

        self.get_logger().info("MoveRobotNode has been started.")

    def joint_state_callback(self, msg):
        temp_positions = []
        for name in self._joint_names:
            if name in msg.name:
                idx = msg.name.index(name)
                temp_positions.append(msg.position[idx])

        if len(temp_positions) == 6:
            self._current_positions = temp_positions
            self._got_initial_pose = True

    def visual_error_callback(self, msg):
        if not self._got_initial_pose:
            self.get_logger().warn("Waiting for robot's initial pose...")
            return

        self.get_logger().info(
            f"PROJECTION -> X: {msg.projected_x:.2f}, Y: {msg.projected_y:.2f}"
        )

        error_u = msg.error_u
        error_v = msg.error_v

        kp_x = 0.00005
        kp_y = 0.00005

        target_positions = list(self._current_positions)

        target_positions[0] = self._current_positions[0] + (error_u * kp_x)

        # Nota: verifique se o sinal '+' sobe ou desce o robô no seu simulador
        target_positions[1] = self._current_positions[1] - (error_v * kp_y)

        self.send_trajectory(target_positions)

    def send_trajectory(self, positions):
        msg = JointTrajectory()
        msg._joint_names = self._joint_names

        point = JointTrajectoryPoint()
        point.positions = positions
        point.time_from_start = Duration(sec=5, nanosec=0)

        msg.points.append(point)

        self._joint_trajectory_publisher.publish(msg)

        self.get_logger().info(f"Publishing trajectory to joints: {positions}")


def main(args=None):
    rclpy.init(args=args)

    node = MoveRobotNode()

    rclpy.spin(node)

    rclpy.shutdown()


if __name__ == "__main__":
    main()
