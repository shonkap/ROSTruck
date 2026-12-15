"""Navigator module: drives to points on the SLAM map. Handles task type "goto".

    task: {"type": "goto", "waypoints": [[x, y] or "place name", ...], "speed": 0.3}

Also takes single goals from other modules (the explorer) on nav/goal
(geometry_msgs/PoseStamped, map frame) and reports on nav/state
(String JSON {"state": "idle|driving|succeeded|failed", "message"}).
nav/cancel (std_msgs/Empty) stops it.

Plans with A* on /map (walls inflated by the truck's radius) and follows the
path with pure pursuit. This truck is car-like (front + rear steer, no skid
steering, can't turn on the spot), so the turn rate is always capped at
speed / min_turn_radius; the radius is raised automatically if fc_bridge's
steering monitor learns that the truck can't turn as tight as configured.

Where to look: _loop runs 10x per second and lists the steps in order.
  truck does nothing          _wait_until_ready
  stops early / drives past   _waypoint_reached
  gives up, "stuck"           _check_progress, then _back_up
  odd route, "no path"        _update_path (the planner itself is in planning.py)
  keeps turning around        _three_point_turn
  too fast / cuts corners     _follow_path
  "localization lost"         _handle_lost
"""
import math

from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Path
from rclpy.node import Node
from std_msgs.msg import Empty, String

from truck_tasks.planning import (ThreePointTurn, heading_error, path_blocked, plan, pure_pursuit,
                                  speed_for_curvature)
from truck_common.guards import LiveObstacles, Obstacles
from truck_common.ros import LATCHED, PoseTracker, jmsg, jparse, run_node
from truck_tasks.places_node import normalize, resolve_waypoints
from truck_tasks.ros_common import MapCache, ModuleAnnouncer


PROGRESS_STEP = 0.05        # m closer to the goal that counts as progress
REAR_STOP = 0.15            # m behind the rear bumper: stop backing out
MIN_REPLAN_GAP = 0.5        # s between replans when something blocks the path
LOST_BACKUP_SPEED = 0.15    # m/s, backing away when localization is lost


class Navigator(Node):
    def __init__(self):
        super().__init__('navigator')
        p = self.declare_parameter
        p('speed', 0.3)                 # m/s in curves (and the base speed)
        p('max_speed', 0.5)             # m/s on straight path sections
        p('lookahead', 0.45)            # m
        p('goal_tolerance', 0.25)       # m
        p('robot_radius', 0.20)         # m, half the truck's width + margin
        p('min_turn_radius', 0.35)      # m, both directions (fc_bridge may raise it)
        p('replan_period', 2.0)         # s
        p('stuck_timeout', 12.0)        # s without getting closer -> back up + replan, then fail
        p('backup_distance', 0.5)       # m to reverse when stuck (car-like: can't pivot out)
        p('backup_speed', 0.2)          # m/s
        p('max_turns', 3)               # three-point turns per waypoint without getting closer
        p('lost_timeout', 30.0)         # s without a pose (VO lost) before the task fails
        p('turnaround_start', 1.75)     # rad (100 deg): path behind us -> 3-point turn
        # rad (23 deg): back to normal path following. Must be small: with turn radius R a
        # point at angle a is only reachable beyond 2 R sin(a) - at 57 deg that's ~0.7 m,
        # so close targets ended up beside the truck again and the turn repeated forever.
        p('turnaround_done', 0.4)
        p('turnaround_max_s', 25.0)     # give up turning after this long (stuck logic takes over)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self._speed = g('speed')
        self._lookahead = g('lookahead')
        self._tol = g('goal_tolerance')
        self._radius = g('robot_radius')
        self._min_r = {'left': g('min_turn_radius'), 'right': g('min_turn_radius')}
        self._replan = g('replan_period')
        self._stuck_timeout = g('stuck_timeout')

        self._map = MapCache(self)
        self._pose = PoseTracker(self)
        self._cmd = self.create_publisher(Twist, 'cmd_vel', 10)
        self._path_pub = self.create_publisher(Path, 'nav/path', 10)
        self._state_pub = self.create_publisher(String, 'nav/state', 10)
        self.create_subscription(PoseStamped, 'nav/goal', self._on_goal, 10)
        self.create_subscription(Empty, 'nav/cancel', lambda m: self._stop('canceled'), 10)
        self.create_subscription(String, 'fc/status', self._on_fc_status, 10)
        self.create_subscription(String, 'fc/steering_report', self._on_steering, 10)
        # nearest obstacle ahead of / behind the bumpers over all collision guards
        self._obstacles = Obstacles(self)
        # what the lidar/cameras see right now (a cat, a person), for planning around it
        self._live = LiveObstacles(self, self._pose.pose)
        self._task = ModuleAnnouncer(self, 'navigator', ['goto'], self._on_task,
                                     lambda: self._stop('aborted'))

        self._places = {}
        self.create_subscription(String, 'places', self._on_places, LATCHED)
        self._goals = []          # remaining waypoints [(x, y)]
        self._from_task = False
        self._path = None
        self._last_plan = -math.inf
        self._best_dist = math.inf
        self._best_time = 0.0
        self._replans_stuck = 0
        self._fc_ok = False
        self._fc_status = ''
        self._backup_until = 0.0
        self._backup_turn = 0.0
        self._lost_since = None
        self._last_lost_backup = -math.inf
        self._turns = 0           # three-point turns since we last got closer
        self._turn = None         # the ThreePointTurn being driven
        self._turning_since = None
        self.create_timer(0.1, self._safe_loop)

    # ------------------------------------------------------------- inputs
    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_fc_status(self, msg):
        self._fc_status = msg.data
        self._fc_ok = 'relaying_cmd_vel=True' in msg.data

    def _on_steering(self, msg):
        rep = jparse(msg)
        if not isinstance(rep, dict):
            return
        for side in ('left', 'right'):
            r = (rep.get(side) or {}).get('min_radius')
            if r and r > self._min_r[side]:
                self.get_logger().info('{} turns limited to radius {:.2f} m (learned by fc_bridge)'.format(side, r))
                self._min_r[side] = r

    def _on_places(self, msg):
        d = jparse(msg)
        if isinstance(d, list):
            self._places = {normalize(p['name']): p for p in d if 'name' in p}

    def _on_task(self, task):
        pts = task.get('waypoints') or []
        try:
            self._goals = resolve_waypoints(pts, self._places)
        except ValueError as exc:
            self._task.feedback('failed', str(exc))
            return
        if not self._goals:
            self._task.feedback('failed', 'no waypoints')
            return
        self._speed = float(task.get('speed', self.get_parameter('speed').value))
        self._from_task = True
        self._start_leg()

    def _on_goal(self, msg):
        self._goals = [(msg.pose.position.x, msg.pose.position.y)]
        self._from_task = False
        self._speed = self.get_parameter('speed').value
        self._start_leg()

    def _start_leg(self):
        self._path = None
        self._last_plan = -math.inf
        self._best_dist = math.inf
        self._best_time = self._now()
        self._replans_stuck = 0
        self._turns = 0
        self._state('driving', 'to ({:.2f}, {:.2f})'.format(*self._goals[0]))

    # ------------------------------------------------------------- outputs
    def _drive(self, speed, turn_rate):
        """Send one drive command (m/s, rad/s; + turn_rate = counter-clockwise)."""
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = speed, turn_rate
        self._cmd.publish(cmd)

    def _state(self, state, message=''):
        self._state_pub.publish(jmsg({'state': state, 'message': message,
                                      'goals': self._goals}))

    def _stop(self, why, ok=False):
        if self._goals:
            self._cmd.publish(Twist())
        self._goals = []
        self._path = None
        self._state('succeeded' if ok else 'failed' if why not in ('canceled', 'aborted') else 'idle', why)
        if self._from_task:
            self._task.feedback('succeeded' if ok else 'failed', why)
        self._from_task = False

    # --------------------------------------------------------------- loop
    def _safe_loop(self):
        # A bug must fail the current task, not kill the module.
        try:
            self._loop()
        except Exception as exc:
            import traceback
            self.get_logger().error('navigator error: {}\n{}'.format(exc, traceback.format_exc()))
            self._stop('internal error: {}'.format(exc))

    def _loop(self):
        """One control step, 10x per second.

        Each step below returns True if it dealt with this tick (it waited,
        stopped or drove the truck itself), and then the rest is skipped.
        """
        if not self._goals:
            return
        pose = self._pose.pose()
        if self._wait_until_ready(pose):
            return
        gx, gy = self._goals[0]
        dist = math.hypot(gx - pose[0], gy - pose[1])
        if self._waypoint_reached(dist):
            return
        now = self._now()
        if self._check_progress(now, pose, dist):
            return
        if self._back_up(now):
            return
        if self._update_path(now, pose):
            return
        min_r = max(self._min_r.values())
        v, w, idx = pure_pursuit(pose, self._path, self._lookahead, self._speed, min_r)
        if self._three_point_turn(now, pose, dist, self._path[idx], min_r):
            return
        self._follow_path(v, w, dist)

    def _wait_until_ready(self, pose):
        """True while the FC, the map or our position is missing."""
        if not self._fc_ok:
            # FC not GUIDED+armed: nothing would move. Don't count this as stuck.
            self._best_time = self._now()
            self._task.feedback('running', 'waiting for FC: GUIDED + armed ({})'.format(self._fc_status))
            return True
        if self._map.map is None:
            self._best_time = self._now()
            self._task.feedback('running', 'waiting for a map (is SLAM running?)')
            return True
        if pose is None:
            self._handle_lost()
            return True
        self._lost_since = None
        return False

    def _waypoint_reached(self, dist):
        """At the waypoint: go on to the next one, or finish. True if reached."""
        last = len(self._goals) == 1
        # intermediate waypoints: switch to the next one a lookahead early, so
        # the truck drives through them instead of cornering on the spot
        if dist >= (self._tol if last else max(self._tol, self._lookahead)):
            return False
        self._goals.pop(0)
        if not self._goals:
            self._stop('arrived', ok=True)
            return True
        self._task.feedback('running', 'waypoint reached, {} left'.format(len(self._goals)))
        self._start_leg()
        return True

    def _check_progress(self, now, pose, dist):
        """Not getting closer for stuck_timeout: start backing out. True = gave up."""
        if dist < self._best_dist - PROGRESS_STEP:
            self._best_dist, self._best_time = dist, now
            self._turns = 0
            return False
        if now - self._best_time <= self._stuck_timeout:
            return False
        self._replans_stuck += 1
        if self._replans_stuck > 2:
            self._stop('stuck: no progress for {:.0f} s'.format(3 * self._stuck_timeout))
            return True
        # Probably nosed into something (a wall the turning circle can't clear):
        # back out on full lock so the nose swings towards where the path goes,
        # like a driver would - straight back just leads into the same wall.
        speed = self.get_parameter('backup_speed').value
        self._backup_until = now + self.get_parameter('backup_distance').value / speed
        toward = self._path[min(len(self._path) - 1, 3)] if self._path else self._goals[0]
        self._backup_turn = math.copysign(speed / max(self._min_r.values()),
                                          heading_error(pose, toward))
        self.get_logger().warn('no progress: backing out turning {}, then replanning'.format(
            'left' if self._backup_turn > 0 else 'right'))
        self._best_time, self._last_plan = now, -math.inf
        self._path = None
        return False

    def _back_up(self, now):
        """Reverse while _check_progress asked for it. True while reversing."""
        if now >= self._backup_until:
            return False
        rear = self._obstacles.rear()
        if rear is not None and rear < REAR_STOP:      # backed up as far as it goes
            self._backup_until = now
            return False
        # yaw-rate semantics hold in reverse (+ = CCW), so the same sign turns the nose that way
        self._drive(-self.get_parameter('backup_speed').value, self._backup_turn)
        self._best_time = now
        return True

    def _update_path(self, now, pose):
        """Plan a new path if one is due. True = no way to the goal, stopped."""
        goal = self._goals[0]
        live = self._live.points()
        if not self._replan_due(now, pose, live):
            return False
        path = plan(self._map.map, pose[:2], goal, self._radius, live)
        if path is None and self._path is None and len(live):
            # nothing to follow (e.g. just backed out) and blocked only by what the
            # sensors see right now, which may move away: plan on the map alone and
            # let the guards hold the truck meanwhile. With a current path, keep it.
            path = plan(self._map.map, pose[:2], goal, self._radius)
        self._last_plan = now
        if path is not None:
            self._path = path
            self._publish_path(path)
        elif self._path is None:
            self._stop('no path to ({:.2f}, {:.2f})'.format(*goal))
            return True
        return False

    def _replan_due(self, now, pose, live):
        """No path yet, the path is old, or something just stepped onto it."""
        if self._path is None or now - self._last_plan > self._replan:
            return True
        # clearance a bit under the planner's own, or every fresh path that hugs an
        # obstacle at exactly robot_radius would count as blocked again
        if now - self._last_plan > MIN_REPLAN_GAP and \
                path_blocked(self._path, live, 0.75 * self._radius, start_xy=pose[:2]):
            self.get_logger().info('obstacle on the path: replanning around it',
                                   throttle_duration_sec=3.0)
            return True
        return False

    def _three_point_turn(self, now, pose, dist, target, min_r):
        """Path leads behind us: a car can't pivot, so do a three-point turn.
        True while turning (or when it gave up)."""
        g = self.get_parameter
        err = heading_error(pose, target)
        if self._turning_since is None:
            if abs(err) <= g('turnaround_start').value or dist <= self._tol:
                return False
            self._turns += 1
            if self._turns > g('max_turns').value:
                # e.g. a point beside the truck, inside its turning circle: every turn
                # ends with it still off to the side. Give up so the caller picks another.
                self._stop('cannot line up with ({:.2f}, {:.2f}): {} three-point turns without '
                           'getting closer'.format(self._goals[0][0], self._goals[0][1], self._turns - 1))
                return True
            self._turning_since = now
            self._turn = ThreePointTurn()
            self.get_logger().info('target behind ({:.0f} deg): three-point turn'.format(math.degrees(err)))
        if abs(err) < g('turnaround_done').value or now - self._turning_since > g('turnaround_max_s').value:
            self._turning_since = None
            return False
        v, w = self._turn.step(now, pose, target, self._map.map, min_r,
                               self._obstacles.front(), self._obstacles.rear())
        self._drive(v, w)
        if not self._turn.boxed_in:
            self._best_time = now  # turning in place isn't "no progress" (unless boxed in)
        self._task.feedback('running', 'three-point turn ({:.0f} deg to go, {}){}'.format(
            math.degrees(abs(err)), 'reversing' if v < 0 else 'forward',
            ' - boxed in' if self._turn.boxed_in else ''))
        return True

    def _follow_path(self, v, w, dist):
        """Normal driving: steer along the path, slower in curves and at the end."""
        # Work in curvature (1/m): the path shape doesn't depend on speed.
        k = w / v if v else 0.0
        side = 'left' if k > 0 else 'right'
        k = max(-1.0 / self._min_r[side], min(1.0 / self._min_r[side], k))   # per-side limit
        v = speed_for_curvature(k, self._speed, max(self._speed, self.get_parameter('max_speed').value))
        if len(self._goals) == 1:
            v *= max(0.4, min(1.0, dist / 0.6))        # slow down for the final stop
        self._drive(v, k * v)
        self._task.feedback('running', '{:.1f} m to waypoint, {} left'.format(dist, len(self._goals)),
                            progress=round(dist, 2))

    def _handle_lost(self):
        """No fresh pose: visual odometry lost tracking. Usually the cameras are
        too close to something (stereo can't see closer than ~0.3 m), so back
        away slowly - that normally brings tracking back."""
        now = self._now()
        if self._lost_since is None:
            self._lost_since = now
            self.get_logger().warn('localization lost (no fresh map->base_link pose)')
        if now - self._lost_since > self.get_parameter('lost_timeout').value:
            self._stop('localization lost for {:.0f} s - check the cameras / SLAM'.format(
                now - self._lost_since))
            return
        speed = 0.0
        if now - self._lost_since > 2.0:
            # Only a real loss pauses the stuck timer. Brief gaps that kept resetting it
            # once let the truck retry an unreachable goal forever.
            self._best_time = now
            # reverse for 3 s, wait 5 s for tracking to come back, repeat
            since_backup = now - self._last_lost_backup
            if since_backup > 8.0:
                self._last_lost_backup = now
            if since_backup < 3.0 or since_backup > 8.0:
                speed = -LOST_BACKUP_SPEED
        self._drive(speed, 0.0)
        self._task.feedback('running', 'localization lost - backing up to recover')

    def _publish_path(self, pts):
        msg = Path()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in pts:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y = x, y
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self._path_pub.publish(msg)


def main(args=None):
    return run_node(Navigator, args)
