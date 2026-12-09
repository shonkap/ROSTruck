"""Clean-exit marker: was the last run shut down on purpose? ROS-free, py3.6.

fc_bridge writes the marker when it stops normally (Ctrl-C, `truck.sh stop`,
docker stop, a Jetson shutdown). A power cut or a crash leaves no marker. At
the next start the marker decides whether the FC's logs are safe to erase:
after a clean stop they are; after a power loss they are kept, because that is
exactly when you want the log.
"""
import os


def take_marker(path):
    """True if the previous run exited cleanly. Removes the marker either way,
    so a run that then dies without cleaning up is not mistaken for clean."""
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        return False
    try:
        os.remove(path)
    except OSError:
        pass
    return True


def write_marker(path):
    path = os.path.expanduser(path)
    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d)
    with open(path, 'w') as f:
        f.write('clean exit\n')
