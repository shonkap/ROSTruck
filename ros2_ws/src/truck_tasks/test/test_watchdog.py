from truck_common.battery import LowBattery, lipo_fraction
from truck_tasks.watchdog import WatchdogLogic, request_poweroff

TASK = {'id': 1, 'type': 'map_room', 'source': 'web'}


def run(w, seconds, voltage, link_ok=True, task=TASK, t0=0.0):
    acts = []
    for i in range(int(seconds)):
        acts += w.update(t0 + i, voltage, link_ok, task)
    return acts


def test_off_by_default_and_no_battery_never_triggers():
    assert run(WatchdogLogic(), 30, 5.0) == []
    assert run(WatchdogLogic(7.0, 6.6), 30, 0.0) == []          # 0 V = not measured
    assert run(WatchdogLogic(7.0, 6.6), 30, float('nan')) == []


def test_low_battery_returns_home_once_after_hold():
    w = WatchdogLogic(7.0, 6.6, hold_s=10)
    acts = run(w, 9, 6.9)
    assert acts == []
    acts = run(w, 20, 6.9, t0=9)
    assert [a[0] for a in acts] == ['return_home']
    # no task running -> nothing to return from
    assert run(WatchdogLogic(7.0, 6.6, hold_s=1), 5, 6.9, task=None) == []


def test_critical_battery_stops():
    w = WatchdogLogic(7.0, 6.6, hold_s=2)
    acts = run(w, 5, 6.5)
    assert ('stop' in [a[0] for a in acts])


def test_link_loss_stops_running_task_once():
    w = WatchdogLogic(link_timeout_s=3)
    acts = run(w, 10, None, link_ok=False)
    assert [a[0] for a in acts] == ['stop']
    run(w, 2, None, link_ok=True, t0=10)                        # link back: re-armed
    assert [a[0] for a in run(w, 10, None, link_ok=False, t0=20)] == ['stop']


def test_low_battery_stops_then_shuts_down_once():
    w = LowBattery(11.2, hold_s=10, delay_s=15)
    acts = [(t, w.update(t, 11.1)) for t in range(60)]
    assert [a for a in acts if a[1]] == [(10, 'stop'), (25, 'shutdown')]


def test_low_battery_survives_recovery_and_a_lost_link_but_not_sag():
    w = LowBattery(11.2, hold_s=10, delay_s=15)
    for t in range(40):                                         # 8 s dips under load, then back up
        assert w.update(t, 10.9 if t % 10 < 8 else 11.6) is None
    w = LowBattery(11.2, hold_s=10, delay_s=15)
    assert [w.update(t, 11.1) for t in range(11)][-1] == 'stop'
    later = [w.update(t, 11.6 if t < 20 else None) for t in range(11, 40)]
    assert later.count('shutdown') == 1                         # motor off -> voltage recovers: still empty


def test_low_battery_ignores_usb_power_no_data_and_off():
    for v in (0.008, None, float('nan'), 12.0):
        w = LowBattery(11.2)
        assert not any(w.update(t, v) for t in range(60))
    assert not any(LowBattery(0.0).update(t, 9.0) for t in range(60))
    w = LowBattery(11.2, hold_s=10, delay_s=15)
    [w.update(t, 11.1) for t in range(12)]
    assert not any(w.update(t, 0.008) for t in range(12, 60))   # pack unplugged: on USB, stay on


def test_lipo_fraction():
    assert lipo_fraction(12.6, 3) == 1.0 and lipo_fraction(9.0, 3) == 0.0
    assert abs(lipo_fraction(11.19, 3) - 0.20) < 0.01
    assert lipo_fraction(0.008, 3) != lipo_fraction(0.008, 3)   # NaN: no pack


def test_poweroff_request_carries_the_boot_id(tmp_path):
    boot = tmp_path / 'boot_id'
    boot.write_text(u'abc-123\n')
    request_poweroff(str(tmp_path / 'req'), str(boot))
    assert (tmp_path / 'req').read_text().strip() == 'abc-123'
