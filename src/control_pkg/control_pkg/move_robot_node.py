from functools import partial

import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PoseStamped
from moveit_msgs.srv import GetPositionFK, GetPositionIK
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from visual_servoing_interfaces.msg import VisualError


class MoveRobotNode(Node):
    def __init__(self):
        super().__init__("move_robot_node")

        self._current_joint_state = JointState()

        self._got_initial_pose = False
        self._is_processing = False
        self._kp = 10**-4
        self._initial_joints = [0.0, 0.0, 0.0, 1.57 / 2, 1.57, 0.0]
        self._moved_to_start = False

        self._fk_client = self.create_client(GetPositionFK, "/compute_fk")

        self._ik_client = self.create_client(GetPositionIK, "/compute_ik")

        self._joint_trajectory_publisher = self.create_publisher(
            JointTrajectory, "/denso_joint_trajectory_controller/joint_trajectory", 1
        )

        self._subscriber = self.create_subscription(
            VisualError, "/vs_error", self.visual_error_callback, 1
        )
        self._joint_state_subscriber = self.create_subscription(
            JointState, "/joint_states", self.joint_state_callback, 1
        )

        self.get_logger().info("MoveRobotNode has been started.")

    def joint_state_callback(self, msg):
        if not self._got_initial_pose:
            self.get_logger().info("First JointState.")

        self._current_joint_state = msg
        self._got_initial_pose = True

        if not self._moved_to_start:
            self.get_logger().info("Moving to initial homing position...")
            self.send_trajectory(self._initial_joints)
            self._moved_to_start = True

    def visual_error_callback(self, msg):
        if not self._got_initial_pose:
            return

        if self._is_processing:
            return
        self._is_processing = True

        self.get_logger().info(f"Visual Error: U={msg.error_u}, V={msg.error_v}")

        fk_request = GetPositionFK.Request()
        fk_request.header.frame_id = "base_link"
        fk_request.fk_link_names = ["J6"]
        fk_request.robot_state.joint_state = self._current_joint_state

        future_fk = self._fk_client.call_async(fk_request)
        future_fk.add_done_callback(partial(self.fk_response_callback, visual_msg=msg))

    def fk_response_callback(self, future, visual_msg):
        self.get_logger().info("Received Forward Kinematics (FK) response.")
        try:
            resp = future.result()

            if resp and resp.pose_stamped:
                current_pose = resp.pose_stamped[0]

                target_pose = PoseStamped()
                target_pose.header.frame_id = "base_link"

                target_pose.pose.position.z = 0.45
                target_pose.pose.orientation.x = 0.0
                target_pose.pose.orientation.y = 1.0
                target_pose.pose.orientation.z = 0.0
                target_pose.pose.orientation.w = 0.0

                delta_x = visual_msg.error_v * self._kp
                delta_y = visual_msg.error_u * self._kp

                target_pose.pose.position.x = current_pose.pose.position.x - delta_x
                target_pose.pose.position.y = current_pose.pose.position.y + delta_y

                self.get_logger().info(
                    f"Applying Delta -> dX: {delta_x:.6f}, dY: {delta_y:.6f}"
                )
                self.get_logger().info(
                    f"Target Pose -> X: {target_pose.pose.position.x:.4f}, Y: {target_pose.pose.position.y:.4f}"
                )

                self.call_ik(target_pose)
            else:
                self.get_logger().error("FK response empty.")

        except Exception as e:
            self.get_logger().error(f"Exception: {str(e)}")

    def call_ik(self, target_pose):
        ik_request = GetPositionIK.Request()
        ik_request.ik_request.group_name = "arm"
        ik_request.ik_request.robot_state.joint_state = self._current_joint_state
        ik_request.ik_request.pose_stamped = target_pose
        ik_request.ik_request.avoid_collisions = True

        ik_request.ik_request.timeout.sec = 0
        ik_request.ik_request.timeout.nanosec = 10**8

        future_ik = self._ik_client.call_async(ik_request)
        future_ik.add_done_callback(self.ik_response_callback)

    def ik_response_callback(self, future):
        self._is_processing = False

        resp = future.result()

        if resp.error_code.val == 1:
            self.send_trajectory(resp.solution.joint_state.position)
        else:
            self.get_logger().warn(f"IK failed: {resp.error_code.val}")

    def send_trajectory(self, positions):
        msg = JointTrajectory()
        msg.joint_names = self._current_joint_state.name

        point = JointTrajectoryPoint()
        point.positions = list(positions)
        point.time_from_start = Duration(sec=0, nanosec=10**9)

        msg.points.append(point)

        self.get_logger().info(f"Publishing trajectory to: {point.positions}")

        self._joint_trajectory_publisher.publish(msg)


def main(args=None):
    rclpy.init(args=args)

    node = MoveRobotNode()

    rclpy.spin(node)

    rclpy.shutdown()


if __name__ == "__main__":
    main()
