"""python3 -m pytest planner/   (or: python3 planner/test_planner.py)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent import Agent, to_task_steps  # noqa: E402
from links import Link, LinkError, LinkSet, parse_links  # noqa: E402


class FakeLink(Link):
    def __init__(self, name, state):
        Link.__init__(self, name, '')
        self.up, self._state, self.sent = True, state, []

    def state(self):
        if not self.up:
            raise LinkError(self.name + ' down')
        return self._state

    def send(self, kind, msg):
        self.state()
        self.sent.append((kind, msg))


class FakeLlm(object):
    model = 'fake'

    def chat(self, text, jpeg):
        self.text, self.jpeg = text, jpeg
        return {'say': 'ok', 'steps': [{'type': 'find_object', 'label': 'shoe'}]}


def rig():
    st = {'requests': [{'id': 1, 'created': 1.0, 'text': 'old'}], 'mission': {}}
    wifi, lora = FakeLink('wifi', st), FakeLink('lora', st)
    a = Agent(LinkSet([wifi, lora]), FakeLlm(), ['shoe'])
    return st, wifi, lora, a


def test_falls_back_to_the_next_link_and_returns():
    _, wifi, lora, a = rig()
    a.tick()
    assert a.links.current is wifi and wifi.sent == [('planner', {'via': 'wifi'})] and not lora.sent
    wifi.up = False
    a.tick()
    assert a.links.current is lora and lora.sent == [('planner', {'via': 'lora'})]
    wifi.up = True
    a.tick()
    assert a.links.current is wifi
    wifi.up = lora.up = False
    assert a.tick() is None and a.links.current is None


def test_answer_goes_over_the_other_link_when_one_drops():
    st, wifi, lora, a = rig()
    a.tick()
    st['mission'] = {'id': 'm', 'ask_id': 1, 'index': 0, 'goal': 'g', 'log': ['stuck']}
    job = a.tick()
    wifi.up = False                                  # lost while the LLM was thinking
    job()
    kind, msg = lora.sent[-1]
    assert kind == 'mission' and msg['ask_id'] == 1 and msg['steps'][0]['label'] == 'shoe'
    assert a.tick() is None                          # each question is answered once


def test_plans_new_requests_only_and_proposes():
    st, wifi, _, a = rig()
    assert a.tick() is None                          # the old request
    st['requests'].append({'id': 2, 'created': 2.0, 'text': 'find my shoe'})
    a.tick()()
    kind, msg = wifi.sent[-1]
    assert kind == 'report' and msg['mission'] and not msg['submitted'] and msg['tasks'][0]['type'] == 'find_object'
    assert a.tick() is None


def test_steps_and_link_list():
    assert to_task_steps([{'type': 'goto', 'place': 'kitchen'}, {'type': 'goto', 'x': 1, 'y': 2}, {'type': 'goto'},
                          {'type': 'find_object'}, {'type': 'dance'}]) == [
        {'type': 'goto', 'waypoints': ['kitchen']}, {'type': 'goto', 'waypoints': [[1, 2]]}]
    assert [x.name for x in parse_links('wifi=http://a:1  vpn=http://b:2')] == ['wifi', 'vpn']
    for bad in ('', 'lora=serial:/dev/x', 'http://a'):
        try:
            parse_links(bad)
            assert False, bad
        except ValueError:
            pass


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
