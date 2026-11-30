"""
Live LI-SLAM with the RealSense D455 + RViz2.

  ros2 launch li_slam li_slam_live.launch.py                      # camera + observer + RViz
  ros2 launch li_slam li_slam_live.launch.py camera:=false use_sim_time:=true
      (then: ros2 bag play <bag> --clock)                         # replay a recorded bag instead
Arguments: camera, rviz, use_sim_time, log_dir, max_landmarks, outlier_gate_m, stale_timeout, profile
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('li_slam')
    L = LaunchConfiguration
    args = [
        DeclareLaunchArgument('camera', default_value='true', description='start realsense2_camera'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('use_sim_time', default_value='false', description='true for bag replay with --clock'),
        DeclareLaunchArgument('log_dir', default_value=os.path.expanduser('~/li_slam_runs/live')),
        DeclareLaunchArgument('max_landmarks', default_value='0', description='0 = use all'),
        DeclareLaunchArgument('outlier_gate_m', default_value='0.3', description='0 = paper form'),
        DeclareLaunchArgument('stale_timeout', default_value='10.0'),
        DeclareLaunchArgument('profile', default_value='640x480x30'),
    ]

    camera = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')),
        launch_arguments={
            'enable_gyro': 'true', 'enable_accel': 'true',
            'align_depth.enable': 'true', 'enable_sync': 'true',
            'rgb_camera.color_profile': L('profile'),
            'depth_module.depth_profile': L('profile'),
        }.items(),
        condition=IfCondition(L('camera')))

    slam = Node(
        package='li_slam', executable='d455_interface', name='d455_interface', output='screen',
        parameters=[{
            'use_sim_time': PythonExpression(["'", L('use_sim_time'), "' == 'true'"]),
            'log_dir': L('log_dir'),
            'max_landmarks': PythonExpression(['int(', L('max_landmarks'), ')']),
            'outlier_gate_m': PythonExpression(['float(', L('outlier_gate_m'), ')']),
            'stale_timeout': PythonExpression(['float(', L('stale_timeout'), ')']),
        }])

    rviz = Node(
        package='rviz2', executable='rviz2', name='rviz2', output='log',
        arguments=['-d', os.path.join(share, 'rviz', 'li_slam_live.rviz')],
        parameters=[{'use_sim_time': PythonExpression(["'", L('use_sim_time'), "' == 'true'"])}],
        condition=IfCondition(L('rviz')))

    return LaunchDescription(args + [camera, slam, rviz])
