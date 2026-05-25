import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import TwistStamped
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from visual_servoing_interfaces.msg import VisualError


class MoveRobotNode(Node):
    """
    ROS 2 node for controlling a robot using visual servoing feedback.
    Subscribes to visual error and joint state topics, computes velocity commands,
    and publishes them to the robot. Handles homing, trajectory, and logging.
    """

    def __init__(self):
        """
        Initialize the MoveRobotNode, set up publishers, subscribers, and control parameters.
        """
        super().__init__("move_robot_node")

        self.declare_parameter("sim", True)
        self._is_simulation = self.get_parameter("sim").get_parameter_value().bool_value

        if self._is_simulation:
            self.get_logger().info("RUNNING IN SIMULATION MODE (use_sim_time=True)")
        else:
            self.get_logger().warn("RUNNING ON REAL ROBOT (use_sim_time=False)")

        self._alpha = 0.85

        self._kp = 0.5
        self._kp_depth = 0.2

        self._max_velocity = 0.2
        self._max_velocity_depth = 0.1

        self._tolerance = 2
        self._tolerance_depth = 0.05

        self._smooth_error_u = 0.0
        self._smooth_error_v = 0.0
        self._smooth_error_depth = 0.0

        self._current_joint_state = JointState()
        # Joint1, Joint2, Joint4, Joint5, Joint3 and Joint6
        self._initial_joints = [
            0.0,
            -0.5,
            0.0,
            1.5,
            1.5,
            0.0 if self._is_simulation else -1.57,
        ]

        self._got_initial_pose = False
        self._moved_to_start = False

        self._window_size = 10
        self._error_u_window = []
        self._error_v_window = []
        self._error_depth_window = []

        self._servo_publisher = self.create_publisher(
            TwistStamped, "/servo_node/delta_twist_cmds", 1
        )

        self._joint_trajectory_publisher = self.create_publisher(
            JointTrajectory, "/denso_joint_trajectory_controller/joint_trajectory", 1
        )

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self._subscriber = self.create_subscription(
            VisualError, "/vs_error", self.visual_error_callback, qos_profile
        )
        self._joint_state_subscriber = self.create_subscription(
            JointState, "/joint_states", self.joint_state_callback, 1
        )

        self.get_logger().info("MoveRobotNode has been started.")

    def joint_state_callback(self, msg):
        """
        Callback for joint state updates. Stores the current joint state and moves the robot to the initial position if needed.
        """
        if not self._got_initial_pose:
            self.get_logger().info("First JointState.")

        self._current_joint_state = msg
        self._got_initial_pose = True

        if not self._moved_to_start:
            self.get_logger().info("Moving to initial homing position...")
            self.send_trajectory(self._initial_joints)
            self._moved_to_start = True

    def visual_error_callback(self, msg):
        """
        Callback for visual error messages. Computes and publishes velocity commands based on the error.
        Stops the robot if the error is within tolerance.
        """
        if not self._got_initial_pose:
            return

        self._error_u_window.append(msg.error_u)
        self._error_v_window.append(msg.error_v)
        self._error_depth_window.append(msg.error_depth)

        if len(self._error_u_window) > self._window_size:
            self._error_u_window.pop(0)
            self._error_v_window.pop(0)
            self._error_depth_window.pop(0)

        avg_error_u = sum(self._error_u_window) / len(self._error_u_window)
        avg_error_v = sum(self._error_v_window) / len(self._error_v_window)
        avg_error_depth = sum(self._error_depth_window) / len(self._error_depth_window)

        if (
            abs(avg_error_u) < self._tolerance
            and abs(avg_error_v) < self._tolerance
            and abs(avg_error_depth) < self._tolerance_depth
        ):
            self.reset_control()
            self.get_logger().info(
                f"Target reached. Robot stopped by tolerance (Error: U={avg_error_u:.2f}, V={avg_error_v:.2f}, Depth={avg_error_depth:.2f})"
            )
            return

        self.get_logger().info(
            f"Visual Error: U={avg_error_u}, V={avg_error_v}, Depth={avg_error_depth}"
        )

        self.save_log(avg_error_u, avg_error_v, avg_error_depth)

        if self._is_simulation:
            self._smooth_error_u = (
                self._alpha * -avg_error_u + (1.0 - self._alpha) * self._smooth_error_u
            )
        else:
            self._smooth_error_u = (
                self._alpha * avg_error_u + (1.0 - self._alpha) * self._smooth_error_u
            )

        self._smooth_error_v = (
            self._alpha * avg_error_v + (1.0 - self._alpha) * self._smooth_error_v
        )

        self._smooth_error_depth = (self._alpha * -avg_error_depth) + (
            1.0 - self._alpha
        ) * self._smooth_error_depth

        twist_msg = TwistStamped()
        twist_msg.header.stamp = self.get_clock().now().to_msg()

        # The values   of x, y, and z depend on the orientation of frame J6 at that moment, including the sign.
        twist_msg.header.frame_id = "J6"

        if self._is_simulation:
            twist_msg.twist.linear.y = np.clip(
                self._smooth_error_u * self._kp, -self._max_velocity, self._max_velocity
            )
            twist_msg.twist.linear.x = np.clip(
                self._smooth_error_v * self._kp, -self._max_velocity, self._max_velocity
            )
        else:
            twist_msg.twist.linear.x = np.clip(
                self._smooth_error_u * self._kp, -self._max_velocity, self._max_velocity
            )
            twist_msg.twist.linear.y = np.clip(
                self._smooth_error_v * self._kp, -self._max_velocity, self._max_velocity
            )

        twist_msg.twist.linear.z = np.clip(
            self._smooth_error_depth * self._kp_depth,
            -self._max_velocity_depth,
            self._max_velocity_depth,
        )

        self._servo_publisher.publish(twist_msg)

    def send_trajectory(self, positions):
        """
        Publishes a joint trajectory to move the robot to the specified joint positions.
        """
        msg = JointTrajectory()
        msg.joint_names = self._current_joint_state.name

        point = JointTrajectoryPoint()
        point.positions = list(positions)
        point.time_from_start = Duration(sec=0, nanosec=10**9)

        msg.points.append(point)

        self.get_logger().info(f"Publishing trajectory to: {point.positions}")

        self._joint_trajectory_publisher.publish(msg)

    def reset_control(self):
        """
        Resets the smoothed error values and stops the robot.
        """
        self._smooth_error_u = 0.0
        self._smooth_error_v = 0.0
        self._smooth_error_depth = 0.0

        self.stop_robot()

    def stop_robot(self):
        """
        Publishes a zero-velocity command to stop the robot.
        """
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "J6"
        self._servo_publisher.publish(msg)

    def save_log(self, error_u, error_v, error_depth):
        """
        Appends the current visual error values to the log file.
        """
        with open("visual_servoing_log.txt", "a") as log_file:
            log_file.write(
                f"{self.get_clock().now().to_msg().sec} {error_u:.2f} {error_v:.2f} {error_depth:.2f}\n"
            )


def main(args=None):
    """
    Main function to initialize and spin the MoveRobotNode.
    """
    rclpy.init(args=args)

    node = MoveRobotNode()

    rclpy.spin(node)

    rclpy.shutdown()


if __name__ == "__main__":
    main()
