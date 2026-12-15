"""Missions: a list of steps the truck carries with it and runs without a link.

The LLM on the PC (docker/docker-compose.llm.yml) splits a request into steps;
the whole list is uploaded at once. Then, on the truck:

    step ok            -> next step; after the last one drive home
    step failed        -> ask the LLM (with the reason). It answers with new steps
    no LLM contact, no answer in time, or asked too often -> drive home
    stop / cancel from anyone, or the watchdog takes over -> the mission ends

Home is where the mission started. Each step is an ordinary task on the task bus.

In:   tasks/mission   {"id": "...", "goal": "...", "steps": [...]}          start (a repeated id is ignored)
                      {"ask_id": n, "steps": [...], "say": "..."}         the LLM's answer ([] = go home)
                      {"cancel": true}
      tasks/planner   {"via": "wifi"}      the LLM is alive, and over which link (every ~2 s)
Out:  tasks/mission_status   (latched, 1 Hz)

These topics are all a link needs. WiFi uses them through the web API
(truck_web: /api/mission, /api/planner). Another radio (LoRa, ...) needs a node
here that relays the same JSON, and a link class on the PC: planner/links.py.
Python 3.6. Mission is ROS-free.
"""
import itertools
import math
import time

STEP_TYPES = ('goto', 'find_object', 'map_room')
MAX_STEPS = 12
ENDED = ('done', 'failed', 'canceled')


def clean_steps(steps):
    """(usable steps, problems). Nothing but the known step types gets through."""
    out, problems = [], []
    if not isinstance(steps, list):
        return [], ['steps must be a list']
    for i, s in enumerate(steps[:MAX_STEPS]):
        kind = s.get('type') if isinstance(s, dict) else None
        try:
            if kind == 'goto':
                pts = []
                for p in s.get('waypoints') or []:
                    if isinstance(p, str) and p.strip():
                        pts.append(p.strip())
                    else:
                        x, y = float(p[0]), float(p[1])
                        if not (math.isfinite(x) and math.isfinite(y)):
                            raise ValueError
                        pts.append([x, y])
                if not pts:
                    raise ValueError
                out.append({'type': kind, 'waypoints': pts})
            elif kind == 'find_object':
                label = str(s.get('label') or '').strip()
                if not label:
                    raise ValueError
                out.append({'type': kind, 'label': label, 'max_minutes': _minutes(s)})
            elif kind == 'map_room':
                out.append({'type': kind, 'max_minutes': _minutes(s)})
            else:
                problems.append('step {}: unknown type {!r}'.format(i + 1, kind))
        except (TypeError, ValueError, IndexError, KeyError):
            problems.append('step {}: unusable {}'.format(i + 1, kind))
    if len(steps) > MAX_STEPS:
        problems.append('only the first {} steps are used'.format(MAX_STEPS))
    return out, problems


def _minutes(s):
    return max(1.0, min(30.0, float(s.get('max_minutes') or 10)))


class Mission(object):
    """update() returns what to publish: ('submit', task) / ('cancel', task_id)."""

    def __init__(self, contact_s=10.0, answer_s=120.0, max_asks=3, max_minutes=30.0):
        self.contact_s, self.answer_s = contact_s, answer_s
        self.max_asks, self.max_s = max_asks, 60.0 * max_minutes
        self._serial = itertools.count(1)
        self.planner_seen = -math.inf
        self.links = {}              # link name -> last heard
        self.mission_id = None
        self.state = 'idle'
        self.goal, self.steps, self.index = '', [], 0
        self.home = None
        self.message, self.log = '', []
        self.ask_id, self.asks, self._asked = 0, 0, 0.0
        self._tag, self._sent, self._task_id = None, 0.0, None
        self._prefix = '{:x}'.format(int(time.time() * 1000))     # tags stay unique over a restart

    @property
    def running(self):
        return self.state in ('running', 'asking', 'going_home')

    def start(self, t, goal, steps, home, mission_id=None):
        if mission_id is not None and mission_id == self.mission_id:
            return None                  # the same upload again
        if self.running:
            return 'a mission is already running'
        steps, problems = clean_steps(steps)
        if not steps:
            return 'no usable steps: ' + '; '.join(problems)
        if home is None:
            return 'the truck does not know where it is yet (no map pose)'
        self.mission_id = mission_id
        self.goal, self.steps, self.index, self.home = str(goal), steps, 0, [home[0], home[1]]
        self.log, self.asks, self._started = [], 0, t
        self._outcome = None
        self._home_tries = 0
        self._note('mission: {} ({} steps)'.format(self.goal, len(steps)))
        for p in problems:
            self._note(p)
        self.state = 'running'
        self._tag = self._task_id = None
        return None

    def planner_alive(self, t, via='?'):
        self.planner_seen = t
        self.links[str(via)[:16]] = t

    def answer(self, t, ask_id, steps, say=''):
        if self.state != 'asking' or ask_id != self.ask_id:
            return 'no such open question'
        steps, problems = clean_steps(steps)
        if say:
            self._note('LLM: ' + str(say)[:300])
        if not steps:
            self._go_home('the LLM has no further steps' + (': ' + '; '.join(problems) if problems else ''), False)
            return None
        self.steps = self.steps[:self.index] + steps      # replaces the failed step and the rest
        self.state = 'running'
        self._tag = None
        return None

    def cancel(self, why):
        """Ends the mission; returns the actions that stop its current step."""
        if not self.running:
            return []
        self._end('canceled', why)
        return [('cancel', self._task_id)] if self._task_id is not None else []

    def _note(self, text):
        self.message = text
        self.log = (self.log + [text])[-30:]

    def _end(self, state, why):
        self.state = state
        self._note(why)

    def _go_home(self, why, ok):
        self._outcome = ok
        self._note(why + ' - driving home')
        self.state = 'going_home'
        self._tag = None

    def _submit(self, t, task):
        self._tag = '{}-{}'.format(self._prefix, next(self._serial))
        self._sent, self._task_id = t, None
        return [('submit', dict(task, source='mission', tag=self._tag, note=self.goal[:80]))]

    def update(self, t, status):
        """status: the task manager's tasks/status dict."""
        if not self.running:
            return []
        active = status.get('active') or {}
        history = status.get('history') or []
        for h in history:
            if h.get('type') == 'stop' and h.get('created', 0) > self._started:
                return self.cancel('stopped by ' + str(h.get('source')))
        if active.get('source') == 'watchdog':
            return self.cancel('the watchdog took over: ' + str(active.get('note', '')))
        if self.state == 'asking':
            if t - self.planner_seen > self.contact_s:
                self._go_home('lost contact with the LLM', False)
            elif t - self._asked > self.answer_s:
                self._go_home('the LLM did not answer in {:.0f} s'.format(self.answer_s), False)
            return []
        out_of_time = self.state == 'running' and t - self._started > self.max_s
        if self._tag is None:
            if out_of_time:
                self._go_home('time is up', False)
            if self.state == 'going_home':
                self._home_tries += 1
                return self._submit(t, {'type': 'goto', 'waypoints': [self.home]})
            if self.index >= len(self.steps):
                self._go_home('all steps done', True)
                return []
            return self._submit(t, self.steps[self.index])

        mine = [x for x in [active] + (status.get('queue') or []) + history if x.get('tag') == self._tag]
        if not mine:
            if t - self._sent > 10.0:
                self._failed(t, 'the task manager did not take the step')
            return []
        task = mine[0]
        self._task_id = task.get('id')
        st = task.get('state')
        if st == 'canceled':
            self._end('canceled', 'step canceled: ' + str(task.get('message', '')))
        elif st == 'succeeded':
            if self.state == 'going_home':
                self._end('done' if self._outcome else 'failed', 'back home' if self._outcome
                          else 'back home, mission not completed')
            else:
                self._note('step {} done: {}'.format(self.index + 1, task.get('message', '')))
                self.index += 1
            self._tag = None
        elif st == 'failed':
            self._failed(t, str(task.get('message', '')))
        elif out_of_time:
            self._go_home('time is up', False)
            return [('cancel', self._task_id)]
        return []

    def _failed(self, t, why):
        self._tag = None
        if self.state == 'going_home':
            if self._home_tries < 2:
                self._note('could not get home ({}), trying once more'.format(why))
            else:
                self._end('failed', 'STRANDED, cannot get home: ' + why)
            return
        self._note('step {} ({}) failed: {}'.format(self.index + 1, self.steps[self.index]['type'], why))
        if t - self.planner_seen > self.contact_s:
            self._go_home('no contact with the LLM', False)
        elif self.asks >= self.max_asks:
            self._go_home('asked the LLM {} times already'.format(self.asks), False)
        else:
            self.asks += 1
            self.ask_id += 1
            self._asked = t
            self.state = 'asking'

    def status(self, t):
        return {'state': self.state, 'id': self.mission_id, 'goal': self.goal, 'steps': self.steps, 'index': self.index,
                'message': self.message, 'log': self.log, 'home': self.home,
                'ask_id': self.ask_id if self.state == 'asking' else None,
                'planner_online': t - self.planner_seen < self.contact_s,
                'links': sorted(n for n, seen in self.links.items() if t - seen < self.contact_s)}


def main(args=None):
    from rclpy.node import Node
    from std_msgs.msg import String
    from truck_common.ros import LATCHED, PoseTracker, jmsg, jparse, run_node

    class MissionNode(Node):
        def __init__(self):
            super().__init__('mission')
            p = self.declare_parameter
            p('contact_s', 10.0)
            p('answer_s', 120.0)
            p('max_asks', 3)
            p('max_minutes', 30.0)
            g = lambda n: self.get_parameter(n).value  # noqa: E731
            self.mission = Mission(g('contact_s'), g('answer_s'), g('max_asks'), g('max_minutes'))
            self._pose = PoseTracker(self, max_age=2.0)
            self._tasks = {}
            self._said = ''
            self._pub = self.create_publisher(String, 'tasks/mission_status', LATCHED)
            self._submit = self.create_publisher(String, 'tasks/submit', 10)
            self._cancel = self.create_publisher(String, 'tasks/cancel', 10)
            self.create_subscription(String, 'tasks/status', self._on_tasks, LATCHED)
            self.create_subscription(String, 'tasks/mission', self._on_mission, 10)
            self.create_subscription(String, 'tasks/planner', self._on_planner, 10)
            self.create_timer(0.5, self._tick)

        def _on_tasks(self, msg):
            self._tasks = jparse(msg) or {}

        def _on_planner(self, msg):
            self.mission.planner_alive(time.time(), (jparse(msg) or {}).get('via', '?'))

        def _on_mission(self, msg):
            d = jparse(msg)
            if not isinstance(d, dict):
                return
            now = time.time()
            if d.get('cancel'):
                self._do(self.mission.cancel('canceled by the operator'))
            elif 'ask_id' in d:
                err = self.mission.answer(now, d['ask_id'], d.get('steps'), d.get('say', ''))
                if err:
                    self.get_logger().warn('answer ignored: ' + err)
            else:
                err = self.mission.start(now, d.get('goal', ''), d.get('steps'), self._pose.pose(), d.get('id'))
                if err:
                    self.get_logger().warn('mission refused: ' + err)
                    if not self.mission.running:
                        self.mission.message = 'refused: ' + err
            self._tick()

        def _do(self, actions):
            for kind, arg in actions:
                if kind == 'submit':
                    self._submit.publish(jmsg(arg))
                else:
                    self._cancel.publish(String(data=str(arg)))

        def _tick(self):
            now = time.time()
            self._do(self.mission.update(now, self._tasks))
            if self.mission.message != self._said:
                self._said = self.mission.message
                self.get_logger().info('[{}] {}'.format(self.mission.state, self._said))
            self._pub.publish(jmsg(self.mission.status(now)))

    return run_node(MissionNode, args)


if __name__ == '__main__':
    main()
