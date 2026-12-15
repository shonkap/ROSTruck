from truck_tasks.mission import Mission, clean_steps
from truck_tasks.task_core import TaskBoard

STEPS = [{'type': 'find_object', 'label': 'red bin'}, {'type': 'goto', 'waypoints': [[1, 2]]}]


class Rig(object):
    """The mission against the real task queue, with a settable clock."""

    def __init__(self):
        self.t = 100.0
        self.b = TaskBoard(clock=lambda: self.t)
        self.m = Mission()

    def start(self, steps=STEPS, home=(0.5, 0.5, 0.0)):
        return self.m.start(self.t, 'fetch', steps, home)

    def step(self, dt=1.0, llm=True):
        self.t += dt
        self.b.register('x', ['goto', 'find_object', 'map_room'])
        if llm:
            self.m.planner_alive(self.t)
        for _ in range(3):
            for kind, arg in self.m.update(self.t, self.b.status()):
                self.b.submit(arg) if kind == 'submit' else self.b.cancel(arg)

    def finish(self, state, msg='', **kw):
        self.b.feedback(self.b.active['id'], state, msg)
        self.step(**kw)


def test_runs_the_steps_without_a_link_then_comes_home():
    r = Rig()
    assert r.start() is None
    r.step(llm=False)
    assert r.b.active['type'] == 'find_object'
    r.finish('succeeded', llm=False)
    assert r.b.active['waypoints'] == [[1.0, 2.0]]
    r.finish('succeeded', llm=False)
    assert r.m.state == 'going_home' and r.b.active['waypoints'] == [[0.5, 0.5]]
    r.finish('succeeded', llm=False)
    assert r.m.state == 'done' and r.b.active is None


def test_stuck_without_llm_goes_home():
    r = Rig()
    r.start()
    r.step(llm=False)
    r.finish('failed', 'stuck', llm=False)
    assert r.m.state == 'going_home' and r.b.active['waypoints'] == [[0.5, 0.5]]
    r.finish('succeeded', llm=False)
    assert r.m.state == 'failed' and 'back home' in r.m.message


def test_stuck_asks_the_llm_and_follows_the_new_steps():
    r = Rig()
    r.start()
    r.step()
    r.finish('failed', 'stuck')
    assert r.m.state == 'asking' and r.b.active is None
    ask = r.m.status(r.t)['ask_id']
    assert r.m.answer(r.t, ask + 1, STEPS) is not None             # stale answer
    assert r.m.answer(r.t, ask, [{'type': 'map_room'}], 'look around first') is None
    r.step()
    assert r.b.active['type'] == 'map_room'
    r.finish('succeeded')
    assert r.m.state == 'going_home'


def test_llm_gone_or_silent_while_asking_goes_home():
    for dt, llm in ((11.0, False), (121.0, True)):
        r = Rig()
        r.start()
        r.step()
        r.finish('failed')
        assert r.m.state == 'asking'
        r.step(dt, llm=llm)
        assert r.m.state == 'going_home'


def test_llm_is_not_asked_forever():
    r = Rig()
    r.start()
    r.step()
    for _ in range(3):
        r.finish('failed')
        assert r.m.answer(r.t, r.m.ask_id, STEPS) is None
        r.step()
    r.finish('failed')
    assert r.m.state == 'going_home'


def test_stop_ends_the_mission_in_every_state():
    r = Rig()
    r.start()
    r.step()
    r.b.submit({'type': 'stop', 'source': 'web'})
    r.step()
    assert r.m.state == 'canceled' and r.b.active is None
    r.step(5)
    assert r.b.active is None
    r.start()                             # the old stop must not end a new mission
    r.step()
    assert r.m.state == 'running'
    r.finish('failed')
    assert r.m.state == 'asking'
    r.step()
    r.b.submit({'type': 'stop', 'source': 'web'})
    r.step()
    assert r.m.state == 'canceled'


def test_watchdog_takes_over_and_the_step_does_not_resume():
    r = Rig()
    r.start()
    r.step()
    r.b.submit({'type': 'goto', 'waypoints': [[0, 0]], 'priority': 9, 'source': 'watchdog'})
    r.step()
    assert r.m.state == 'canceled'
    assert r.b.active['source'] == 'watchdog' and r.b.queue == []


def test_stranded_when_home_is_unreachable():
    r = Rig()
    r.start()
    r.step(llm=False)
    for _ in range(3):
        r.finish('failed', 'no path', llm=False)
    assert r.m.state == 'failed' and 'STRANDED' in r.m.message and r.b.active is None


def test_only_known_steps_get_through():
    ok, bad = clean_steps([{'type': 'teleop', 'v': 9}, {'type': 'goto', 'waypoints': [['a', 1]]}, 'x',
                           {'type': 'goto', 'waypoints': ['kitchen', [1, 2]]}, {'type': 'find_object'},
                           {'type': 'map_room', 'max_minutes': 999}])
    assert ok == [{'type': 'goto', 'waypoints': ['kitchen', [1.0, 2.0]]}, {'type': 'map_room', 'max_minutes': 30.0}]
    assert len(bad) == 4
    r = Rig()
    assert r.start(steps=[]) and r.start(home=None) and r.m.state == 'idle'


def test_repeated_upload_is_ignored_and_links_are_tracked():
    r = Rig()
    assert r.m.start(r.t, 'a', STEPS, (0, 0, 0), 'm1') is None
    r.step(llm=False)
    assert r.m.start(r.t, 'a', STEPS, (0, 0, 0), 'm1') is None and len(r.b.history) == 0
    assert r.m.start(r.t, 'b', STEPS, (0, 0, 0), 'm2') is not None      # busy
    r.m.planner_alive(r.t, 'wifi')
    r.m.planner_alive(r.t + 8, 'lora')
    assert r.m.status(r.t + 9)['links'] == ['lora', 'wifi']
    assert r.m.status(r.t + 12)['links'] == ['lora']
