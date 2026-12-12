"""LiPo state of charge from voltage, and the low-battery shutdown. ROS-free, py3.6.

The FC's own percentage counts mAh from its current sensor, which reads ~14 A
at rest on this truck, so it falls to 0 % in minutes. Voltage is what we trust.
It sags under load, so a percentage read while driving is on the low side.
"""
import math

# resting volts per cell -> % (typical LiPo)
CURVE = ((3.27, 0), (3.61, 5), (3.69, 10), (3.71, 15), (3.73, 20), (3.75, 25), (3.77, 30), (3.79, 35),
         (3.80, 40), (3.82, 45), (3.84, 50), (3.85, 55), (3.87, 60), (3.91, 65), (3.95, 70),
         (3.98, 75), (4.02, 80), (4.08, 85), (4.11, 90), (4.15, 95), (4.20, 100))
MIN_CELL = 2.5          # V: below this there is no pack on the FC's sensor (USB power only)


def lipo_fraction(voltage, cells):
    """0..1, or NaN when no pack is measured."""
    if voltage is None or math.isnan(voltage) or cells <= 0 or voltage < MIN_CELL * cells:
        return float('nan')
    v = voltage / cells
    if v <= CURVE[0][0]:
        return 0.0
    for (v0, p0), (v1, p1) in zip(CURVE, CURVE[1:]):
        if v <= v1:
            return (p0 + (p1 - p0) * (v - v0) / (v1 - v0)) / 100.0
    return 1.0


class LowBattery(object):
    """Below `threshold` volts for hold_s -> 'stop'; delay_s later -> 'shutdown'.

    Once it said 'stop' it stays decided: the voltage recovers when the motor
    stops, but the pack is still empty. Only the pack going away (USB power)
    cancels it. update() takes None when there is no recent reading."""

    def __init__(self, threshold=0.0, hold_s=10.0, delay_s=15.0, min_voltage=MIN_CELL * 3):
        self.threshold, self.hold, self.delay = threshold, hold_s, delay_s
        self.min_voltage = min_voltage
        self._since = self.stopped_at = None
        self.requested = False

    def update(self, t, voltage):
        if self.threshold <= 0:
            return None
        known = voltage is not None and not math.isnan(voltage)
        if known and voltage < self.min_voltage:
            self._since = self.stopped_at = None
            self.requested = False
            return None
        if self.stopped_at is not None:
            if not self.requested and t - self.stopped_at >= self.delay:
                self.requested = True
                return 'shutdown'
            return None
        if not known or voltage >= self.threshold:
            self._since = None
            return None
        if self._since is None:
            self._since = t
        if t - self._since >= self.hold:
            self.stopped_at = t
            return 'stop'
        return None
