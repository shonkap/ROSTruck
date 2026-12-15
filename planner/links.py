"""Ways to reach the truck from the PC. The agent tries them in the order given.

    LINKS="wifi=http://172.16.0.17:8080"
    LINKS="wifi=http://172.16.0.17:8080 lora=serial:/dev/ttyUSB0"      (once a LoRa link exists)

To add a radio: subclass Link, put it in KINDS, and run a node on the truck that
relays the same JSON to tasks/mission, tasks/planner and tasks/reports and sends
back tasks/mission_status and tasks/requests (see truck_tasks/mission.py).
A slow radio should keep state() small: 'mission' and 'requests' are all the
agent really needs; pose, landmarks, places and battery make better plans.
Messages may arrive twice: the truck ignores a repeated mission id or answer.
"""
import json
import urllib.request


class LinkError(Exception):
    pass


class Link(object):
    has_camera = False

    def __init__(self, name, address):
        self.name, self.address = name, address

    def state(self):
        """The truck's state as a dict (like GET /api/state)."""
        raise NotImplementedError

    def send(self, kind, msg):
        """kind: 'mission' | 'planner' | 'report'."""
        raise NotImplementedError

    def camera(self):
        """A JPEG from the truck, or None."""
        return None


class HttpLink(Link):
    """The truck's web API, over WiFi or any other IP network."""
    has_camera = True

    def _call(self, path, body=None, timeout=3.0):
        req = urllib.request.Request(self.address.rstrip('/') + path, headers={'Content-Type': 'application/json'},
                                     data=None if body is None else json.dumps(body).encode())
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except (OSError, ValueError) as exc:
            raise LinkError('{}: {}'.format(self.name, exc))

    def state(self):
        try:
            return json.loads(self._call('/api/state').decode())
        except ValueError as exc:
            raise LinkError('{}: {}'.format(self.name, exc))

    def send(self, kind, msg):
        self._call('/api/' + kind, msg)

    def camera(self):
        try:
            return self._call('/api/camera.jpg')
        except LinkError:
            return None


KINDS = {'http': HttpLink, 'https': HttpLink}


def parse_links(text):
    out = []
    for part in text.split():
        name, _, address = part.partition('=')
        kind = address.split(':', 1)[0]
        if not address or kind not in KINDS:
            raise ValueError('link {!r}: use name=address with one of {}'.format(part, ', '.join(sorted(KINDS))))
        out.append(KINDS[kind](name, address))
    if not out:
        raise ValueError('no links given')
    return out


class LinkSet(object):
    """Uses the first link that works; goes back to a better one as soon as it returns."""

    def __init__(self, links):
        self.links = links
        self.current = None

    def poll(self):
        """State over the best working link. Raises LinkError if none works."""
        errors = []
        for link in self.links:
            try:
                state = link.state()
                link.send('planner', {'via': link.name})
                self.current = link
                return state
            except LinkError as exc:
                errors.append(str(exc))
        self.current = None
        raise LinkError('; '.join(errors))

    def send(self, kind, msg):
        errors = []
        for link in ([self.current] if self.current else []) + [x for x in self.links if x is not self.current]:
            try:
                return link.send(kind, msg)
            except LinkError as exc:
                errors.append(str(exc))
        raise LinkError('; '.join(errors))

    def camera(self):
        return self.current.camera() if self.current and self.current.has_camera else None
