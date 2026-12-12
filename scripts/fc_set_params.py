#!/usr/bin/env python3
"""Change FC parameters safely: full backup first, set, read back, log.

    .venv/bin/python scripts/fc_set_params.py --profile safety          # arming + mode switch
    .venv/bin/python scripts/fc_set_params.py --profile indoor          # no-GPS ExtNav (see README)
    .venv/bin/python scripts/fc_set_params.py WP_SPEED=1.5 CRUISE_SPEED=1.5
    .venv/bin/python scripts/fc_set_params.py --restore backups/fc_params_2026-11-07_2301.parm
    .venv/bin/python scripts/fc_set_params.py --profile safety --dry-run

Every run writes backups/fc_params_<timestamp>.parm (ALL params, before any
change) and appends old -> new to backups/fc_param_changes.log. Python 3.6 ok.
"""
import argparse
import os
import sys
import time

from pymavlink import mavutil

from fc_link import default_conn, fetch_params, set_param, wait_autopilot, write_parm

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKUPS = os.path.join(REPO, 'backups')

PROFILES = {
    # Deliberate arming + mode on channel 4, the FlySky FS-GT5's 3-way switch (it
    # sends only 6 channels): 1000 MANUAL, 1500 HOLD, 2000 GUIDED (Jetson drives).
    # RCMAP_YAW moves off ch4 (to ch7, a constant 1500 on the GT5): arming refuses
    # while the yaw channel isn't centred ("Yaw (RC4) is not neutral"). Reboot after.
    # RC3_OPTION 31: the GT5's ch3 push button (2000 while held) = motor emergency stop.
    'safety': [('ARMING_REQUIRE', 1), ('MODE_CH', 4), ('RCMAP_YAW', 7), ('RC3_OPTION', 31),
               # 3S LiPo at ~20 % (3.73 V/cell) for 10 s -> HOLD, with or without the Jetson
               ('BATT_LOW_VOLT', 11.2), ('BATT_LOW_TIMER', 10), ('BATT_FS_LOW_ACT', 2),
               ('MODE1', 0), ('MODE2', 0), ('MODE3', 4), ('MODE4', 4), ('MODE5', 15), ('MODE6', 15)],
    # Indoor: EKF navigates on the SLAM pose from fc_bridge (vision_pose: true). Reboot after.
    'indoor': [('GPS1_TYPE', 0), ('VISO_TYPE', 1), ('VISO_DELAY_MS', 50),
               ('EK3_SRC1_POSXY', 6), ('EK3_SRC1_VELXY', 6), ('EK3_SRC1_POSZ', 1),
               ('EK3_SRC1_VELZ', 0), ('EK3_SRC1_YAW', 6), ('COMPASS_USE', 0)],
}
REBOOT_NEEDED = {'RCMAP_YAW', 'GPS1_TYPE', 'VISO_TYPE', 'EK3_SRC1_POSXY', 'EK3_SRC1_VELXY', 'EK3_SRC1_POSZ',
                 'EK3_SRC1_VELZ', 'EK3_SRC1_YAW', 'COMPASS_USE'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('changes', nargs='*', help='NAME=VALUE ...')
    ap.add_argument('--profile', choices=sorted(PROFILES))
    ap.add_argument('--restore', metavar='PARM_FILE', help='set every param that differs from this backup')
    ap.add_argument('--conn', default=default_conn())
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    wanted = []
    if args.profile:
        wanted += PROFILES[args.profile]
    for c in args.changes:
        n, v = c.split('=', 1)
        wanted.append((n.strip().upper(), float(v)))
    if args.restore:
        with open(args.restore) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    n, v = line.replace('\t', ',').replace(' ', ',').split(',')[:2]
                    wanted.append((n, float(v)))
    if not wanted:
        ap.error('nothing to change (give NAME=VALUE, --profile or --restore)')

    m = mavutil.mavlink_connection(args.conn, baud=115200, source_system=255)
    if wait_autopilot(m) is None:
        print('no autopilot heartbeat on ' + args.conn)
        return 1
    print('connected to system {} on {}; downloading all params for the backup...'.format(
        m.target_system, args.conn))
    params, total = fetch_params(m)
    if not total or len(params) < total:
        print('only got {}/{} params - refusing to change anything without a full backup'.format(
            len(params), total))
        return 1
    os.makedirs(BACKUPS, exist_ok=True)
    stamp = time.strftime('%Y-%m-%d_%H%M%S')
    backup = os.path.join(BACKUPS, 'fc_params_{}.parm'.format(stamp))
    write_parm(backup, params, 'full FC parameter backup before fc_set_params.py, ' + stamp)
    print('backup: {} ({} params)'.format(os.path.relpath(backup, REPO), len(params)))

    todo = []
    for n, v in wanted:
        if n not in params:
            print('  SKIP  {} - no such parameter on this FC'.format(n))
            continue
        if abs(params[n][0] - v) < 1e-4:
            continue
        todo.append((n, params[n][0], v, params[n][1]))
    if not todo:
        print('nothing to do - already set.')
        return 0
    for n, old, new, _ in todo:
        print('  {:<16s} {:g} -> {:g}'.format(n, old, new))
    if args.dry_run:
        print('dry run: nothing written.')
        return 0

    failed, reboot = [], False
    with open(os.path.join(BACKUPS, 'fc_param_changes.log'), 'a') as log:
        for n, old, new, ptype in todo:
            got = set_param(m, n, new, ptype)
            ok = got is not None
            log.write('{} {} {:g} -> {:g} {}\n'.format(stamp, n, old, new, 'ok' if ok else 'FAILED'))
            print('  {}  {} = {:g}'.format('OK  ' if ok else 'FAIL', n, got if ok else old))
            if not ok:
                failed.append(n)
            reboot |= n in REBOOT_NEEDED
    if reboot:
        print('\nReboot the FC for these to take effect (power cycle, or MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN).')
    print('undo with: scripts/fc_set_params.py --restore {}'.format(os.path.relpath(backup, REPO)))
    return 0 if not failed else 1


if __name__ == '__main__':
    sys.exit(main())
