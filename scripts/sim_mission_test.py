#!/usr/bin/env python3
"""Missions in the simulator as on the truck: no GPS, lidar-only mapper. Run INSIDE the sim container:

    python3 scripts/sim_mission_test.py           # needs no LLM: plays its part over the web API
    python3 scripts/sim_mission_test.py --keep    # leave the sim running afterwards

1. mission: find the red bin, come back, without any LLM contact
2. tour of the room on lidar position alone
3. a step fails and no LLM answers -> comes home
4. a step fails, the "LLM" answers with another step -> does it, comes home
"""
import argparse
import math
import sys
import threading
import time

from simtest import SimTest, api, arm, run_task, state, stop_sim, wait_for

TOUR = [[0.8, 0.8], [1.2, -0.8], [0.0, -1.2], [-1.2, -0.8], [-1.0, 0.8], [0.0, 0.0]]


def run_mission(goal, steps, timeout, on_ask=None):
    """Upload it and wait for the end. Returns (mission status, every state seen)."""
    mid = '{}-{}'.format(goal, time.time())
    start = state()['pose']
    api('/api/mission', {'id': mid, 'goal': goal, 'steps': steps})
    seen, answered, end = [], None, time.time() + timeout
    while time.time() < end:
        time.sleep(1.0)
        m = state().get('mission') or {}
        if m.get('id') != mid:
            continue
        if not seen or seen[-1] != m['state']:
            seen.append(m['state'])
        if m.get('ask_id') is not None and m['ask_id'] != answered and on_ask:
            answered = m['ask_id']
            api('/api/mission', {'ask_id': m['ask_id'], 'steps': on_ask, 'say': 'try this'})
        if m['state'] in ('done', 'failed', 'canceled'):
            p = state()['pose']
            m['from_start'] = math.hypot(p[0] - start[0], p[1] - start[1])
            return m, seen
    return state().get('mission') or {}, seen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--keep', action='store_true')
    args = ap.parse_args()
    t = SimTest('MISSION TEST', '/tmp/mission_launch.log')
    try:
        t.launch(True, ['lidar_map:=true', 'planner:=false'])
        if not t.check('GUIDED + armed', arm()):
            return t.summary()
        wait_for(lambda: state().get('pose'), 30)
        m, seen = run_mission('find the bin', [{'type': 'find_object', 'label': 'red bin'}], 400)
        t.check('found the bin and came back', m.get('state') == 'done' and m['from_start'] < 0.4,
                '{} {} {:.2f} m from start'.format(seen, m.get('log'), m.get('from_start', 99)))

        for wp in TOUR:
            h = run_task({'type': 'goto', 'waypoints': [wp]}, 150)
            t.check('tour {}'.format(wp), h and h['state'] == 'succeeded', h and h['message'])

        bad = [{'type': 'goto', 'waypoints': [[9.0, 9.0]]}]        # outside the room
        m, seen = run_mission('stuck, no LLM', bad, 200)
        t.check('stuck without LLM: comes home', m.get('state') == 'failed' and 'asking' not in seen
                and 'back home' in m['message'], '{} {}'.format(seen, m.get('log')))

        alive = [True]

        def check_in():
            while alive[0]:
                api('/api/planner', {'via': 'test'})
                time.sleep(2.0)
        threading.Thread(target=check_in, daemon=True).start()
        wait_for(lambda: state()['mission']['planner_online'], 10)
        m, seen = run_mission('stuck, LLM helps', bad, 250, on_ask=[{'type': 'goto', 'waypoints': [[0.8, 0.8]]}])
        t.check('stuck with LLM: new steps, then home', m.get('state') == 'done' and 'asking' in seen,
                '{} {}'.format(seen, m.get('log')))
        alive[0] = False
        t.check('no node crashed / internal errors', not t.crashed())
    finally:
        if not args.keep:
            stop_sim()
    return t.summary()


if __name__ == '__main__':
    sys.exit(main())
