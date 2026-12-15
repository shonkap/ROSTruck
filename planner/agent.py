"""Plans missions for the truck with a local LLM (Ollama). Runs on the PC.

    ./scripts/llm.sh start          (docker/docker-compose.llm.yml)

1. takes requests typed into "Ask the planner" on the truck's web page
2. has the LLM split them into steps, showing it the truck's camera picture
3. posts the steps to the page. "Run these tasks" uploads them all to the truck,
   which then drives on its own (AUTO_RUN=true skips the button)
4. when the truck gets stuck it asks; the LLM answers with new steps

The truck checks every step again and only knows the three step types, so a
confused model can send it to a silly place but can't steer it. Standard library only.
"""
import base64
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

from links import LinkError, LinkSet, parse_links

SCHEMA = {
    'type': 'object',
    'properties': {
        'say': {'type': 'string', 'description': 'One to three sentences for the operator.'},
        'steps': {'type': 'array', 'maxItems': 12, 'items': {
            'type': 'object',
            'properties': {
                'type': {'type': 'string', 'enum': ['goto', 'find_object', 'map_room']},
                'place': {'type': 'string'},
                'x': {'type': 'number'},
                'y': {'type': 'number'},
                'label': {'type': 'string'},
                'max_minutes': {'type': 'number'},
            },
            'required': ['type'],
        }},
    },
    'required': ['say', 'steps'],
}

SYSTEM = """You plan missions for a small indoor RC truck. You never steer it; you give it a list of steps and it drives them on its own, with its own obstacle avoidance. It drives back to its start by itself after the last step, so never add a step for that.

Step types, the only things it can do:
- goto: drive to a saved place ("place": its exact name) or to map coordinates in metres ("x", "y").
- find_object: explore, including areas it has never seen, until its detector recognises "label", then park next to it. Set "max_minutes".
- map_room: explore and map everything it can reach. Set "max_minutes".

Rules:
- To get to an object, use find_object with its label, whether or not it has been seen before. The label must be one the detector knows.
- Use goto only with a place or coordinates that are in the truck state. Never invent coordinates or places.
- It has no gripper: it cannot pick up, push or carry anything. If asked to fetch something, plan to find it and say that it cannot pick it up.
- If nothing useful can be done, give no steps and say why.
- Use as few steps as possible. Keep "say" short and plain.
The picture, if there is one, is what its front camera sees right now."""


def compact(state):
    """What the LLM gets to know about the truck."""
    def xy(p):
        return {'x': round(p['x'], 1), 'y': round(p['y'], 1)}
    pose, m = state.get('pose'), state.get('mission') or {}
    return {
        'in_view': sorted({d['label'] for d in state.get('detections') or []}),
        'truck_at': None if not pose else {'x': round(pose[0], 1), 'y': round(pose[1], 1)},
        'battery': (state.get('battery') or {}).get('voltage'),
        'places': [dict(xy(p), name=p['name']) for p in state.get('places') or []],
        'objects_seen': [dict(xy(p), label=p['label']) for p in state.get('landmarks') or []],
        'mission': {k: m.get(k) for k in ('state', 'goal', 'steps', 'index')} if m.get('goal') else None,
    }


def to_task_steps(steps):
    """The LLM's flat steps -> the truck's. Anything incomplete is dropped."""
    out = []
    for s in steps or []:
        kind = s.get('type')
        if kind == 'goto':
            if s.get('place'):
                out.append({'type': kind, 'waypoints': [s['place']]})
            elif 'x' in s and 'y' in s:
                out.append({'type': kind, 'waypoints': [[s['x'], s['y']]]})
        elif kind == 'find_object' and s.get('label'):
            out.append({'type': kind, 'label': s['label'], 'max_minutes': s.get('max_minutes') or 10})
        elif kind == 'map_room':
            out.append({'type': kind, 'max_minutes': s.get('max_minutes') or 10})
    return out


class Ollama(object):
    def __init__(self, url, model, timeout=110.0, threads=0):
        self.options = {'temperature': 0.1, 'num_ctx': 8192, 'num_predict': 800}
        if threads:
            self.options['num_thread'] = threads
        self.url, self.model, self.timeout = url.rstrip('/'), model, timeout

    def _post(self, path, body, timeout):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(),
                                     {'Content-Type': 'application/json'})
        return urllib.request.urlopen(req, timeout=timeout)

    def prepare(self):
        """Download the model on first use and load it. Retries until it works."""
        while True:
            try:
                last = ''
                with self._post('/api/pull', {'model': self.model}, 600) as r:
                    for line in r:
                        d = json.loads(line.decode())
                        if d.get('error'):
                            raise ValueError(d['error'])
                        pct = '{} {:.0%}'.format(d.get('status', ''), int(20 * d.get('completed', 0) / d['total']) / 20) \
                            if d.get('total') else d.get('status', '')
                        if pct != last:
                            log(pct)
                            last = pct
                break
            except (OSError, ValueError) as exc:
                if self._have_model():
                    break                           # offline, but it's already here
                log('cannot get {} ({}), retrying'.format(self.model, exc))
                time.sleep(10)
        while True:                     # loading it the first time can take minutes on a CPU
            try:
                self.chat('Answer with no steps.', None, 900.0)
                break
            except (OSError, ValueError, KeyError) as exc:
                log('the model does not answer yet ({}), retrying'.format(exc))
                time.sleep(5)
        log('{} is ready'.format(self.model))

    def _have_model(self):
        try:
            with urllib.request.urlopen(self.url + '/api/tags', timeout=5) as r:
                return any(m.get('name') == self.model for m in json.loads(r.read().decode())['models'])
        except (OSError, ValueError, KeyError):
            return False

    def chat(self, text, jpeg, timeout=None):
        msg = {'role': 'user', 'content': text}
        if jpeg:
            msg['images'] = [base64.b64encode(jpeg).decode()]
        with self._post('/api/chat', {
                'model': self.model, 'stream': False, 'format': SCHEMA, 'think': False, 'keep_alive': '60m',
                'messages': [{'role': 'system', 'content': SYSTEM}, msg],
                'options': self.options}, timeout or self.timeout) as r:
            return json.loads(json.loads(r.read().decode())['message']['content'])


def log(text):
    print(time.strftime('%H:%M:%S ') + text, flush=True)


class Agent(object):
    def __init__(self, links, llm, labels=(), auto_run=False):
        self.links, self.llm, self.labels, self.auto_run = links, llm, list(labels), auto_run
        self.ready = False
        self._seen = None               # request ids already handled
        self._answered = None
        self._was_connected = None

    def _ask(self, state, text):
        labels = self.labels or state.get('detector_labels')
        if labels:
            text += '\nLabels the detector knows: ' + ', '.join(labels)
        plan = self.llm.chat('Truck state: {}\n{}'.format(json.dumps(compact(state)), text), self.links.camera())
        if not isinstance(plan, dict):
            raise ValueError('the model did not answer with a plan')
        return plan.get('say', ''), to_task_steps(plan.get('steps'))

    def tick(self):
        """One look at the truck. Returns the job to do now, or None."""
        try:
            state = self.links.poll()
        except LinkError as exc:
            if self._was_connected is not False:
                log('no link to the truck: {}'.format(exc))
            self._was_connected = False
            return None
        if self._was_connected != self.links.current.name:
            log('connected to the truck over ' + self.links.current.name)
            self._was_connected = self.links.current.name
        keys = [(r.get('id'), r.get('created')) for r in state.get('requests') or []]
        if self._seen is None:
            self._seen = set(keys)      # requests from before we started are stale
        m = state.get('mission') or {}
        ask = (m.get('id'), m.get('ask_id'))
        if m.get('ask_id') is not None and ask != self._answered:
            self._answered = ask
            return lambda: self.help(state, m)
        for r, key in zip(state.get('requests') or [], keys):
            if key not in self._seen:
                self._seen.add(key)
                return lambda: self.plan(state, r)
        return None

    def plan(self, state, req):
        t0 = time.time()
        log('request: {}'.format(req.get('text')))
        try:
            say, steps = self._ask(state, 'The operator asks: {}'.format(req.get('text')))
        except (OSError, ValueError, KeyError) as exc:
            say, steps = 'The LLM failed: {}'.format(exc), []
        log('  {:.1f} s: {} {}'.format(time.time() - t0, say, json.dumps(steps)))
        auto = self.auto_run and bool(steps)
        if auto:
            self.links.send('mission', {'id': 'a{}-{:.0f}'.format(req.get('id'), t0), 'goal': req.get('text'),
                                        'steps': steps})
        self.links.send('report', {'request_id': req.get('id'), 'request': req.get('text'), 'title': 'Plan',
                                   'text': say, 'tasks': steps, 'mission': True, 'submitted': auto,
                                   'planner': self.llm.model})

    def help(self, state, m):
        t0 = time.time()
        log('the truck is stuck: {}'.format(m.get('message')))
        try:
            say, steps = self._ask(state, (
                'The truck is stuck on step {} of its mission "{}".\nWhat happened so far:\n{}\n'
                'Give the steps to do from here instead; they replace the failed step and everything after it. '
                'Do not repeat what failed. Give no steps to send it home.').format(
                    m.get('index', 0) + 1, m.get('goal'), '\n'.join(m.get('log') or [])))
        except (OSError, ValueError, KeyError) as exc:
            say, steps = 'the LLM failed: {}'.format(exc), []
        log('  {:.1f} s: {} {}'.format(time.time() - t0, say, json.dumps(steps)))
        self.links.send('mission', {'ask_id': m['ask_id'], 'steps': steps, 'say': say})


def main():
    env = os.environ.get
    agent = Agent(LinkSet(parse_links(env('LINKS', 'wifi=http://172.16.0.17:8080'))),
                  Ollama(env('OLLAMA_URL', 'http://ollama:11434'), env('LLM_MODEL', 'qwen3-vl:8b-instruct'),
                         threads=int(env('LLM_THREADS') or 0)),
                  [s.strip() for s in env('LABELS', '').split(',') if s.strip()],
                  env('AUTO_RUN', 'false').lower() == 'true')
    agent.llm.prepare()                 # only then check in: "reachable" means it can answer
    busy = [None]

    def work(job):
        try:
            job()
        except LinkError as exc:
            log('answer not delivered: {}'.format(exc))
        except Exception as exc:
            log('error: {!r}'.format(exc))

    while True:                         # keeps checking in while the LLM thinks
        if busy[0] is not None and busy[0].is_alive():
            try:
                agent.links.poll()
            except LinkError:
                pass
        else:
            job = agent.tick()
            if job is not None:
                busy[0] = threading.Thread(target=work, args=(job,), daemon=True)
                busy[0].start()
        time.sleep(2.0)


if __name__ == '__main__':
    sys.exit(main())
