"""Everything that runs on the truck's Jetson.

    ros2 launch truck_bringup truck.launch.py                    # FC bridge + cameras + TF
    ros2 launch truck_bringup truck.launch.py slam:=true         # + RTAB-Map (when built)
    ros2 launch truck_bringup truck.launch.py cameras:=false     # FC bridge only
    ros2 launch truck_bringup truck.launch.py publish_compressed:=true   # stream to the PC
    web page: http://<jetson-ip>:8080   (tasks:=false to disable)

Running SLAM on the PC instead (until RTAB-Map is built on the Nano): run this
with publish_compressed:=true on the Jetson, and on the PC
    ros2 launch truck_bringup slam.launch.py compressed:=... (see README)
"""
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node

from truck_bringup.rig_launch import rectify_container, rig_tfs, safety_and_detection


def _setup(context, *args, **kwargs):
    share = get_package_share_directory('truck_bringup')
    with open(os.path.join(share, 'config', 'rig.yaml')) as f:
        rig = yaml.safe_load(f)
    calib_dir = LaunchConfiguration('calibration_dir').perform(context)
    map_dir = os.path.join(os.path.expanduser(LaunchConfiguration('maps_dir').perform(context)),
                           LaunchConfiguration('map_name').perform(context))
    if not os.path.isdir(map_dir):
        os.makedirs(map_dir)
    # image_proc only passes pictures on once the cameras are calibrated. The detector
    # can recognise things without that, just not say where they are.
    calibrated = all(os.path.exists(os.path.join(calib_dir, s + '.yaml')) for s in ('left', 'right'))
    detector_params = {'backend': 'yolox',
                       'model': os.path.join(LaunchConfiguration('models_dir').perform(context),
                                             LaunchConfiguration('detector_model').perform(context) + '.onnx')}
    if not calibrated:
        detector_params.update(left_topic='stereo/left/image_raw', right_topic='stereo/right/image_raw')
    return rig_tfs(rig) + safety_and_detection(
        rig, 'stereo/left/image_rect_color', 'stereo/right/image_rect', detector_params=detector_params) + [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('fc_bridge'), 'launch', 'fc_bridge.launch.py')),
            launch_arguments={'connection': LaunchConfiguration('fc'),
                              'vision_pose': LaunchConfiguration('indoor')}.items(),
            condition=IfCondition(PythonExpression(["'", LaunchConfiguration('fc'), "' != 'none'"]))),
        Node(
            package='truck_bringup', executable='stereo_camera_node', name='stereo_camera_node',
            output='screen', respawn=True, respawn_delay=3.0,
            condition=IfCondition(LaunchConfiguration('cameras')),
            parameters=[os.path.join(share, 'config', 'cameras.yaml'), {
                'left_calibration': os.path.join(calib_dir, 'left.yaml'),
                'right_calibration': os.path.join(calib_dir, 'right.yaml'),
                'publish_compressed': LaunchConfiguration('publish_compressed'),
            }]),
        # Rectified images for the collision guard, detector and SLAM - always
        # on with the cameras (SLAM may run on the PC, or not at all).
        rectify_container([('left', 'image_rect_color'), ('right', 'image_rect')],
                          condition=IfCondition(LaunchConfiguration('cameras'))),
        # RPLidar A1 (Slamtec driver, built into the Jetson image)
        Node(package='rplidar_ros', executable='rplidar_node', name='rplidar', output='screen',
             condition=IfCondition(LaunchConfiguration('lidar')), respawn=True, respawn_delay=3.0,
             parameters=[{'serial_port': LaunchConfiguration('lidar_port'), 'serial_baudrate': 115200,
                          'frame_id': 'laser', 'angle_compensate': True, 'inverted': False,
                          'scan_mode': 'Sensitivity'}]),
        # Lidar-only map for the web page when no real SLAM runs here.
        Node(package='truck_bringup', executable='lidar_mapper', name='lidar_mapper', output='screen',
             condition=IfCondition(PythonExpression([
                 "'", LaunchConfiguration('lidar'), "' == 'true' and '", LaunchConfiguration('lidar_map'),
                 "' == 'true' and '", LaunchConfiguration('slam'), "' != 'true'"])),
             parameters=[{'file': os.path.join(map_dir, 'lidar_map.npz')}], respawn=True, respawn_delay=3.0),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('truck_tasks'), 'launch', 'tasks.launch.py')),
            launch_arguments={'places_file': os.path.join(map_dir, 'places.json'),
                              'map_dir': map_dir}.items(),
            condition=IfCondition(LaunchConfiguration('tasks'))),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'slam.launch.py')),
            # rectification already runs above; SLAM just consumes image_rect*
            launch_arguments={'rectify': 'false', 'rect_topics': 'true',
                              'lidar': LaunchConfiguration('lidar'),
                              'odom': LaunchConfiguration('odom'),
                              'database': os.path.join(map_dir, 'rtabmap.db'),
                              'localization': LaunchConfiguration('localization'),
                              'start_at': LaunchConfiguration('start_at'),
                              'fresh_map': LaunchConfiguration('fresh_map')}.items(),
            condition=IfCondition(LaunchConfiguration('slam'))),
    ]


def generate_launch_description():
    # The calibration lives in the source tree so it's versioned with the rig;
    # in the Jetson container the repo is at /workspace.
    default_calib = os.environ.get(
        'RCTRUCK_CALIB_DIR', '/workspace/ros2_ws/src/truck_bringup/config/camera_info')
    return LaunchDescription([
        DeclareLaunchArgument('fc', default_value='/dev/fc0',
                              description="FC connection, or 'none' for cameras only"),
        DeclareLaunchArgument('cameras', default_value='true'),
        DeclareLaunchArgument('slam', default_value='false'),
        DeclareLaunchArgument('lidar', default_value='false',
                              description='RPLidar A1 on lidar_port (+ fused into SLAM)'),
        DeclareLaunchArgument('lidar_map', default_value='false',
                              description='simple lidar-only live map (no loop closure); off with slam:=true'),
        DeclareLaunchArgument('indoor', default_value='false',
                              description='no GPS: feed the map pose to the FC (needs lidar_map or slam, and '
                                          'fc_set_params.py --profile indoor on the FC)'),
        DeclareLaunchArgument('lidar_port', default_value='/dev/rplidar'),
        DeclareLaunchArgument('odom', default_value='auto',
                              description="SLAM odometry: 'auto' (lidar if present), 'stereo' or 'lidar'"),
        DeclareLaunchArgument('maps_dir', default_value='~/.ros/maps'),
        DeclareLaunchArgument('map_name', default_value='default',
                              description='map folder: RTAB-Map database, map PNG, places'),
        DeclareLaunchArgument('start_at', default_value='origin',
                              description="localization: truck starts at the map's origin ('origin') or where the last session ended ('last')"),
        DeclareLaunchArgument('localization', default_value='false',
                              description='true = relocalize in map_name instead of mapping'),
        DeclareLaunchArgument('fresh_map', default_value='true',
                              description='mapping: start map_name from scratch (false = extend)'),
        DeclareLaunchArgument('detector', default_value='false',
                              description='recognise objects in the camera picture'),
        DeclareLaunchArgument('detector_model', default_value='yolox_tiny',
                              description='yolox_tiny (better) or yolox_nano (faster)'),
        DeclareLaunchArgument('models_dir', default_value='/opt/models'),
        DeclareLaunchArgument('guard', default_value='true',
                              description='collision guards: stereo (and lidar with lidar:=true)'),
        DeclareLaunchArgument('tasks', default_value='true',
                              description='task manager + navigator + explorer + web page :8080'),
        DeclareLaunchArgument('publish_compressed', default_value='false'),
        DeclareLaunchArgument('calibration_dir', default_value=default_calib),
        OpaqueFunction(function=_setup),
    ])
