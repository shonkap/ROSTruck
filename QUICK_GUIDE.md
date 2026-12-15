# Quick guide

The short version. Full details are in the [README](README.md).

## Safety first

- **The transmitter always wins.** The 3-way switch picks who drives:

  | Switch | Mode | Who drives |
  |---|---|---|
  | low | MANUAL | you |
  | middle | HOLD | nobody, the truck stops |
  | high | GUIDED | the Jetson |

- **Emergency: hold the push button on channel 3.** It cuts the motor.
- The software never arms the truck or changes the mode. The Jetson can only drive
  when **you** have armed it **and** switched to GUIDED.
- **To arm:** throttle at zero, hold the steering to the right.
- First test after any change to driving or steering: **wheels off the ground**.
- The collision guards don't see things **lower than 5 cm** (cables, rug edges).
  Behind the truck, the lidar only sees things about 26 cm up.

## Run the real truck (on the Jetson, in the repo folder)

| I want to | Command |
|---|---|
| start | `./scripts/truck.sh start` |
| stop | `./scripts/truck.sh stop` |
| see what it's doing | `./scripts/truck.sh logs` |
| check if it's running | `./scripts/truck.sh status` |
| start by itself at power-up | `./scripts/truck.sh autostart on` |
| change what runs | edit `docker/truck.env`, then `./scripts/truck.sh restart` |

Web page: `http://<jetson-ip>:8080` (map, waypoints, *Map room*, STOP)

Run `stop` before unplugging the battery if you are in the middle of mapping,
or the last minutes of the map can be lost.

## Run the simulator (on the PC, in the repo folder)

```bash
docker compose -f docker/docker-compose.sim.yml up -d          # first time: add --build
docker compose -f docker/docker-compose.sim.yml exec sim bash  # opens a shell inside

# inside that shell:
cd ros2_ws && colcon build --symlink-install && source install/setup.bash
ros2 launch truck_sim sim.launch.py

# in a second shell (same "exec sim bash" command): be the pilot
source ros2_ws/install/setup.bash
ros2 run truck_sim sim_ctl guided arm
```

- Web page: <http://localhost:8080>
- 3D view: <http://localhost:6080/vnc.html>
- Stop everything (inside the shell): `./sim/stop_sim.sh` from the repo folder

## Give it a mission (LLM, on the PC, in the repo folder)

| I want to | Command |
|---|---|
| set up the GPU (once, asks for sudo) | `./scripts/install-docker-gpu.sh` |
| start the LLM for the real truck | `./scripts/llm.sh start` |
| start it for the simulator | `./scripts/llm.sh start sim` |
| stop it / see what it does | `./scripts/llm.sh stop` / `./scripts/llm.sh logs` |

Type the request into *Ask the planner* on the web page, then press *Run these tasks*.
If the truck gets stuck it asks the LLM; with no answer it drives back to where it started.
It needs GUIDED, so on the real truck this waits for the indoor setup (see below).

## Check and fix

| Job | Command |
|---|---|
| Is the flight controller OK? (changes nothing) | `.venv/bin/python scripts/fc_check.py` |
| Preview a flight controller change | `.venv/bin/python scripts/fc_set_params.py --profile safety --dry-run` |
| Undo a flight controller change | `.venv/bin/python scripts/fc_set_params.py --restore backups/<file>.parm` |
| Calibrate the cameras | `python3 scripts/stereo_calibrate.py run` |
| Check the calibration | `python3 scripts/stereo_calibrate.py check` |
| Recognise objects (boxes on the web page) | add `detector:=true` to `docker/truck.env`, then `./scripts/truck.sh restart` |
| Run the tests (inside the sim shell) | `./scripts/run_tests.sh` |

`fc_set_params.py` saves a full backup in `backups/` before every change.

## It isn't working

| Problem | Check |
|---|---|
| Truck won't move | Is it armed? Is the switch on GUIDED? The task on the web page says what it's waiting for |
| GUIDED is refused indoors | There is no GPS indoors, so the FC needs a position from the map. This was not set up on the real FC as of 2026-12-12: README, *Indoor driving (no GPS)* |
| Stops for no reason | Web page: the *ahead* and *behind* distances show what the guards see |
| No web page | `./scripts/truck.sh status`, then `./scripts/truck.sh logs` |
| Cameras left/right swapped, or bad depth | `python3 scripts/stereo_calibrate.py check` |
| FC not found | USB cable, then `scripts/fc_check.py`. Only one program can use the FC at a time |
| Jetson switched itself off | Low battery: at 11.2 V the truck stops, then the Jetson powers off (if `./scripts/install-battery-shutdown.sh` was run on it once) |

## Rules for changing code

- Code in `ros2_ws` must run on **Python 3.6** (that's what the Jetson has).
- Try it in the simulator before the real truck.
- Change it on the PC, push, then `git pull` on the Jetson.
- **Never put passwords or API keys in this repo.**
