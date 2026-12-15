#!/usr/bin/env python3
"""Does QUICK_GUIDE.md still match the code? Run by scripts/run_tests.sh.

    python3 scripts/check_quick_guide.py

Checks the facts that are dangerous or annoying when wrong: files and truck.sh
commands it mentions, the mode switch, the emergency button, the shutdown
voltage. If one fails, fix the guide (or this check, if the wording changed).
"""
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODES = {0: 'MANUAL', 4: 'HOLD', 15: 'GUIDED'}


def read(path):
    with open(os.path.join(REPO, path), encoding='utf-8') as f:
        return f.read()


def find_problems():
    guide = read('QUICK_GUIDE.md')
    problems = []

    for path in sorted(set(re.findall(r'(?:scripts|docker|sim)/[\w./-]+\.(?:sh|py|yml|env)', guide))):
        if not os.path.exists(os.path.join(REPO, path)):
            problems.append('mentions {}, which does not exist'.format(path))

    truck_sh = read('scripts/truck.sh')
    for cmd in sorted(set(re.findall(r'truck\.sh (\w+)', guide))):
        if not re.search(r'^\s+{}\)'.format(cmd), truck_sh, re.M):
            problems.append('mentions "truck.sh {}", which truck.sh does not know'.format(cmd))

    # what fc_set_params.py --profile safety puts on the flight controller
    params = {n: float(v) for n, v in re.findall(r"\('(\w+)', ([\d.]+)\)", read('scripts/fc_set_params.py'))}
    for position, param in (('low', 'MODE1'), ('middle', 'MODE3'), ('high', 'MODE5')):
        mode = MODES.get(params.get(param), '?')
        if not re.search(r'\| {} \| {} \|'.format(position, mode), guide):
            problems.append('switch position "{}" should be {} ({})'.format(position, mode, param))
    button = [n[2:-7] for n, v in params.items() if re.match(r'RC\d+_OPTION$', n) and v == 31]
    if not button or 'button on channel {}.'.format(button[0]) not in guide:
        problems.append('emergency button should be on channel {}'.format(button[0] if button else '?'))

    volts = re.search(r'^TRUCK_LAUNCH_ARGS=.*shutdown_voltage:=([\d.]+)', read('docker/truck.env'), re.M)
    if volts and 'at {} V the truck stops'.format(volts.group(1)) not in guide:
        problems.append('shutdown voltage should be {} V (docker/truck.env)'.format(volts.group(1)))
    return problems


def main():
    problems = find_problems()
    for p in problems:
        print('QUICK_GUIDE.md ' + p)
    print('quick guide OK' if not problems else '{} problem(s): update QUICK_GUIDE.md'.format(len(problems)))
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
