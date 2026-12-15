# Code map

Where things are, and where to look when something goes wrong.
Setup and commands are in the [README](../README.md).

## The big picture

```
 SENSE                  UNDERSTAND              DECIDE                 ACT

 cameras ──► stereo_camera_node ─┐
 lidar   ──► scan ───────────────┼─► SLAM ──► map + position
 FC      ──► fc_bridge (gyro) ───┘                 │
                                                   ▼
 web page / planner ──► task_manager ──► navigator or explorer
                                                   │ cmd_vel (speed + turn rate)
                                                   ▼
 cameras, lidar, map ──► guards ──────────────► fc_bridge ──► FC ──► motor + steering
                         (speed limits)
```

Every box is a separate program (a ROS *node*). They never call each other.
They send messages on named *topics*. To follow a message from one program to
the next, search the code for the topic name, e.g. `cmd_vel`.

The guards sit outside the driving code on purpose: whoever sends `cmd_vel`,
`fc_bridge` applies the guards' speed limits before anything reaches the motor.

## Something is wrong: where do I look?

| What you see | Start here |
|---|---|
| Truck does nothing on a task | `navigator.py` → `_wait_until_ready` (it reports what it is waiting for) |
| "stuck: no progress" | `navigator.py` → `_check_progress`, `_back_up` |
| "no path to ..." or an odd route | `navigator.py` → `_update_path`; the search is `planning.py` → `plan` |
| Keeps doing three-point turns | `navigator.py` → `_three_point_turn`; the manoeuvre is `planning.py` → `ThreePointTurn` |
| "localization lost" | `navigator.py` → `_handle_lost`, then check the cameras and SLAM |
| Stops for nothing, or doesn't stop | the three guards below; the shared maths is `guards.py` |
| Explores badly | `explorer.py`; where to go next is `planning.py` → `frontiers` |
| Task stays in the queue | `task_core.py` (the rules), `task_manager.py` (the node) |
| No camera images, or pairs dropped | `stereo_camera_node.py` → `_open_cameras`, `_next_dual_pair` |
| Bad depth | recalibrate with `scripts/stereo_calibrate.py run`, then `stereo_pair.py` |
| Object in the wrong place on the map | `detector_node.py`, `detection.py` |
| Flight controller link or settings | run `scripts/fc_check.py`, then `mavlink_bridge_node.py` |
| Steers too much or too little | `steering_monitor.py` |

## The packages (`ros2_ws/src/`)

**`fc_bridge`**: the only program that talks to the flight controller

| File | Job |
|---|---|
| `mavlink_bridge_node.py` | FC messages ↔ ROS topics; sends `cmd_vel` to the FC |
| `safety.py` | applies the guards' speed limits |
| `steering_monitor.py` | learns how sharply the truck really turns |
| `vision.py` | gives the FC our SLAM position (there is no GPS indoors) |
| `conversions.py` | FC axes and angles ↔ ROS axes and angles |
| `clean_exit.py` | remembers whether the last shutdown was on purpose |

**`truck_bringup`**: sensors, guards, mapping

| File | Job |
|---|---|
| `stereo_camera_node.py` | two cameras → matched left/right images |
| `stereo_pair.py` | shared stereo code |
| `collision_guard.py` | guard 1: cameras, low things ahead |
| `scan_guard.py` | guard 2: lidar, all round, at lidar height |
| `detector_node.py`, `detection.py` | find objects and put them on the map |
| `lidar_mapper.py`, `scan_matcher.py` | simple live map from the lidar alone |
| `stereo_check.py` | tool: how good is the camera calibration? |
| `recorder_node.py`, `map_saver.py`, `truck_keys.py` | tools: record a run, save the map, drive by keyboard |
| `launch/truck.launch.py` | starts everything on the real truck |
| `launch/slam.launch.py` | SLAM (RTAB-Map) and its settings |

**`truck_tasks`**: deciding what to do and driving there

| File | Job |
|---|---|
| `task_manager.py`, `task_core.py` | the queue: which task runs now |
| `navigator.py` | drive to a point |
| `explorer.py` | drive around until the room is mapped or an object is found |
| `planning.py` | route finding and steering maths, no ROS in it |
| `map_guard.py` | guard 3: obstacles remembered in the map |
| `places_node.py` | named places ("kitchen") |
| `watchdog.py` | low battery or lost link → go home or stop |

**The others**

| Package | Job |
|---|---|
| `truck_web` | the web page |
| `truck_planner` | plain-language requests → tasks |
| `truck_common` | helpers used everywhere (ROS, images, guards, battery) |
| `truck_sim` | simulator only; not used on the truck |

## How to read a node

1. The text at the top of the file: what it does, what goes in and out.
2. `__init__`: the settings, then the topics it listens to and publishes.
3. The functions `__init__` hands over, e.g. `create_subscription(..., self._on_goal, ...)`
   or `create_timer(0.1, self._safe_loop)`. ROS calls these later, when a message
   arrives or the timer fires. That is why you won't find a normal call to them.

## Words used in the code

| Word | Meaning |
|---|---|
| FC | flight controller, the board that drives the motor and servos |
| GUIDED + armed | the FC state in which it accepts our drive commands |
| `cmd_vel` | drive command: speed (m/s) and turn rate (rad/s, + = left when driving forward) |
| pose | position and heading: x, y, yaw |
| `base_link` | the truck's own reference point; x = forward, y = left |
| SLAM | building the map and finding our place in it at the same time |
| disparity | how far a point shifts between the left and right image; bigger = closer |
| occupancy grid | the map as squares: free, occupied or unknown |
| frontier | the edge between mapped and unknown space |
| latched | a topic that gives its last message to anyone who connects later |
