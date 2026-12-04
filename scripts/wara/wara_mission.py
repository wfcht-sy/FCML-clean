#!/usr/bin/env python3
"""
WARA+FCML experiment script.

Runs one experiment condition: boot PX4 → set reboot params → restart → wind → fly → save results.

Supports all controller baselines.  Each invocation runs one (controller × wind × wara) combo.
For multi-controller sweeps, use the companion shell script or --all-controllers.

Usage:
    # Single experiment (by name)
    python3 scripts/wara/wara_mission.py --exp nowind_wara_on

    # Single experiment (explicit)
    python3 scripts/wara/wara_mission.py --wind nowind --wara 1 --controller FCML

    # All six baselines on one experiment condition
    python3 scripts/wara/wara_mission.py --exp nowind_wara_on --all-controllers
"""

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import asyncio, subprocess, argparse, time, signal, shutil, glob
import numpy as np
import pandas as pd
from datetime import datetime
from mavsdk import System
from mavsdk.offboard import PositionNedYaw, VelocityNedYaw, AccelerationNed, Attitude

from scripts.missions.online_mission_compare import get_controller
from config import FCML_MODEL_PATH, EVAL_RESULTS_DIR, PX4_DIR, DEFAULT_FLIGHT_ALTITUDE_M

# ============================================================
# Experiment configuration
# ============================================================
WIND_PARAMS = {
    # Format: MeanX MeanY MeanZ GustX GustY GustZ
    'nowind':     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    '35wind':     [4.2, 0.0, 0.0, 0.0, 0.0, 0.0],
    '70wind':     [8.5, 0.0, 0.0, 0.0, 0.0, 0.0],
    '70p20sint':  [8.5, 0.0, 0.0, 2.4, 0.0, 0.0],
    '100wind':    [12.1, 0.0, 0.0, 0.0, 0.0, 0.0],
}

# All experiments are WARA=ON; wind is the only axis.
# Controller is supplied via --controller (default FCML).
EXPERIMENTS = {
    'nowind_wara_on':     {'wind': 'nowind',    'wara': 1},
    '35wind_wara_on':     {'wind': '35wind',    'wara': 1},
    '70wind_wara_on':     {'wind': '70wind',    'wara': 1},
    '70p20sint_wara_on':  {'wind': '70p20sint', 'wara': 1},
    '100wind_wara_on':    {'wind': '100wind',   'wara': 1},
}

# All controller baselines the paper uses
ALL_CONTROLLERS = ['Baseline', 'INDI', 'L1', 'Neural-Fly', 'FCML', 'NoTriplet']

# ============================================================
# Paths
# ============================================================
WARA_RESULTS_DIR = os.path.join(EVAL_RESULTS_DIR, 'wara')
FLIGHT_LOG_INDEX = os.path.join(WARA_RESULTS_DIR, 'flight_log_index.csv')

# PX4 SITL wavelet build — where .ulg files land during simulation
PX4_ULOG_DIR     = os.path.join(PX4_DIR, 'build', 'px4_sitl_wavelet', 'rootfs', 'log')

WIND_SCRIPT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'set_wind.sh'))

# ============================================================
# Timing constants
# ============================================================
PX4_STARTUP_WAIT = 10
CONNECT_TIMEOUT  = 20.0
GPS_TIMEOUT      = 20.0
WIND_TIMEOUT     = 10
FLIGHT_DURATION  = 90.0
MAX_RETRIES      = 3

os.makedirs(WARA_RESULTS_DIR, exist_ok=True)
# Note: WARA_RESULTS_DIR also serves as the log directory (ulog + meta)


# ============================================================
# Helpers
# ============================================================

def timestamp_str() -> str:
    """Compact timestamp for filenames, e.g. '20260709_143052'."""
    return datetime.now().strftime('%Y%m%d_%H%M%S')



# ============================================================
# Flight log management
# ============================================================

def snapshot_ulogs() -> set:
    """Return set of all .ulg paths currently under PX4_ULOG_DIR."""
    existing = set()
    if os.path.isdir(PX4_ULOG_DIR):
        for root, _, files in os.walk(PX4_ULOG_DIR):
            for f in files:
                if f.endswith('.ulg'):
                    existing.add(os.path.join(root, f))
    return existing


def find_new_ulog(before: set) -> str | None:
    """Return the newest .ulg that appeared since the snapshot was taken."""
    after = set()
    if os.path.isdir(PX4_ULOG_DIR):
        for root, _, files in os.walk(PX4_ULOG_DIR):
            for f in files:
                if f.endswith('.ulg'):
                    after.add(os.path.join(root, f))
    new = after - before
    if not new:
        return None
    # If multiple new ulogs appeared (unlikely but possible), pick the latest
    return max(new, key=os.path.getmtime)


def copy_flight_log(ts: str, controller: str, wind: str,
                    ulog_snapshot: set) -> str | None:
    """
    Find the PX4 .ulg that was created during this flight (by diffing against
    a pre-flight snapshot), and copy it to the experiment logs directory.
    Returns the destination basename, or None if no new log was found.
    """
    src = find_new_ulog(ulog_snapshot)
    if src is None:
        print("  [WARN] No new ulog file found in PX4 log directory.")
        return None

    dest_name = f"{ts}_{controller}_{wind}.ulg"
    dest_path = os.path.join(WARA_RESULTS_DIR, dest_name)

    try:
        shutil.copy2(src, dest_path)
        print(f"  [Log] Copied ulog → {dest_path}")
        return dest_name
    except Exception as e:
        print(f"  [ERROR] Failed to copy ulog: {e}")
        return None


def update_flight_log_index(ts: str, controller: str, wind: str, wara: int,
                            actual_duration: float, ulog_file: str | None,
                            meta_file: str | None, csv_file: str | None,
                            status: str = 'ok'):
    """Append a row to the flight-log index CSV."""
    row = pd.DataFrame([{
        'timestamp':      ts,
        'controller':     controller,
        'wind':           wind,
        'wara':           wara,
        'duration_s':     f'{actual_duration:.1f}',
        'ulog_file':      ulog_file or '',
        'meta_file':      meta_file or '',
        'eval_csv':       csv_file or '',
        'status':         status,
    }])
    # Append; write header only if file is new
    write_header = not os.path.isfile(FLIGHT_LOG_INDEX)
    row.to_csv(FLIGHT_LOG_INDEX, mode='a', index=False, header=write_header)
    print(f"  [Index] Updated {FLIGHT_LOG_INDEX}")


def save_experiment_metadata(ts: str, controller: str, wind: str, wara: int,
                             actual_duration: float,
                             eval_csv_path: str | None,
                             ulog_file: str | None,
                             altitude: float = DEFAULT_FLIGHT_ALTITUDE_M,
                             controller_params: dict | None = None,
                             atk_countdown_ms: int = 7000,
                             attack_time_s: float | None = None) -> str | None:
    """Save key-value metadata CSV alongside the flight log.

    Records parameters that PX4's ulog does *not* capture — controller
    type, wind settings, gain values, Python-side configuration, etc.
    Returns the metadata filename or None.
    """
    meta_name = f"{ts}_{controller}_{wind}_meta.csv"
    meta_path = os.path.join(WARA_RESULTS_DIR, meta_name)

    # Gather the metadata rows
    meta = [
        ('experiment_timestamp',    ts),
        ('controller',              controller),
        ('wind_condition',          wind),
        ('wind_params',             str(WIND_PARAMS[wind])),
        ('wara_enabled',            str(wara)),
        ('mass',                    '1.5'),
        ('hover_thrust',            '0.70581'),
        ('flight_altitude_m',       f'{altitude:.1f}'),
        ('flight_duration_planned', f'{FLIGHT_DURATION + atk_countdown_ms/1000:.0f}'),
        ('flight_duration_actual',  f'{actual_duration:.2f}'),
        ('post_attack_duration_s',  str(FLIGHT_DURATION)),
        ('px4_startup_wait_s',      str(PX4_STARTUP_WAIT)),
        ('connect_timeout_s',       str(CONNECT_TIMEOUT)),
        ('gps_timeout_s',           str(GPS_TIMEOUT)),
        ('max_retries',             str(MAX_RETRIES)),
        ('ulog_file',               ulog_file or ''),
        ('eval_csv',                os.path.basename(eval_csv_path) if eval_csv_path else ''),
        # PD gains (shared across all controllers)
        ('kp_x', '5.0'), ('kp_y', '5.0'), ('kp_z', '5.0'),
        ('kd_x', '3.5'), ('kd_y', '3.5'), ('kd_z', '3.5'),
        ('ki_x', '0.2'), ('ki_y', '0.2'), ('ki_z', '0.2'),
        # Attack parameters (set by PX4 defaults / Phase 1)
        ('atk_apply_type',   '1'),   # set in Phase 4
        ('atk_countdown_ms', str(int(atk_countdown_ms))),
        ('attack_time_s',   f'{attack_time_s:.2f}' if attack_time_s is not None else ''),
        ('atk_gyro1_amp',   '4.0'),  # compiled default
        ('atk_gyro1_frq',   '20.0'), # compiled default
        # WARA
        ('wav_gyr_wd_en',   str(wara)),
    ]

    # Append controller-specific parameters (e.g. learning rates, filter constants)
    if controller_params:
        for k, v in sorted(controller_params.items()):
            meta.append((k, v))

    df = pd.DataFrame(meta, columns=['key', 'value'])
    df.to_csv(meta_path, index=False)
    print(f"  [Meta] Saved {meta_path} ({len(df)} entries)")
    return meta_name


# ============================================================
# Process management
# ============================================================

def cleanup_processes():
    """Kill stale PX4/Gazebo/MAVSDK processes and temp files."""
    for name in ['px4', 'gzserver', 'gzclient', 'mavsdk_server']:
        subprocess.run(['pkill', '-9', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ros_log = os.path.expanduser('~/.ros/log')
    if os.path.isdir(ros_log):
        shutil.rmtree(ros_log, ignore_errors=True)
    for p in glob.glob(os.path.expanduser('~/.gazebo/client-*')):
        shutil.rmtree(p, ignore_errors=True)
    time.sleep(3)  # let OS release sockets


def start_px4():
    """Launch PX4 SITL + Gazebo (windy variant). Returns Popen handle."""
    env = os.environ.copy()
    env['HEADLESS'] = '1'
    return subprocess.Popen(
        ['make', 'px4_sitl_wavelet', 'gazebo-classic_iris__windy'],
        cwd=PX4_DIR, env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def kill_px4_session(proc=None):
    """Kill PX4 process group, then pkill stragglers."""
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass
    for name in ['px4', 'gzserver', 'gzclient', 'mavsdk_server']:
        subprocess.run(['pkill', '-9', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


async def try_connect(drone, timeout=CONNECT_TIMEOUT):
    """Retry MAVSDK connection; returns False on timeout."""
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        try:
            await asyncio.wait_for(
                drone.connect(system_address="udpin://0.0.0.0:14540"), timeout=10.0)
            return True
        except Exception as e:
            last_err = e
            await asyncio.sleep(2.0)
    print(f"  [ERROR] Connection failed after {timeout}s: {last_err}")
    return False


async def wait_for_gps(drone, timeout=GPS_TIMEOUT):
    """Wait for GPS lock; returns False on timeout."""
    try:
        async def _wait():
            async for h in drone.telemetry.health():
                if h.is_global_position_ok and h.is_home_position_ok:
                    return
        await asyncio.wait_for(_wait(), timeout=timeout)
        return True
    except asyncio.TimeoutError:
        return False


# ============================================================
# Main experiment coroutine
# ============================================================

async def run_experiment(wind: str, wara: int, controller: str = 'FCML',
                         altitude: float = DEFAULT_FLIGHT_ALTITUDE_M,
                         atk_countdown_ms: int = 7000):
    """Run a single experiment with the given condition and controller."""
    ts       = timestamp_str()
    alt_z    = -altitude   # NED: negative = up
    csv_path = os.path.join(WARA_RESULTS_DIR, f"{ts}_{controller}_{wind}.csv")

    # Snapshot PX4 ulog directory BEFORE starting PX4, so we can identify
    # the .ulg that belongs to *this* flight after shutdown.
    ulog_snapshot = snapshot_ulogs()

    print(f"\n{'='*60}")
    print(f"  [{ts}] Controller={controller}  wind={wind}  wara={'ON' if wara else 'OFF'}")
    print(f"{'='*60}")

    # All variables referenced in finally must be defined before try
    px4_proc        = None
    drone           = None
    ctrl            = None
    telemetry_tasks = []

    # Track whether the flight actually completed (vs early crash)
    flight_completed = False

    try:
        # ============================================================
        # Phase 1: 1st PX4 boot — set reboot-required params
        # ============================================================
        print("\n[Phase 1] Cleaning up and starting PX4 (1st boot)...")
        cleanup_processes()
        px4_proc = start_px4()
        print(f"  Waiting {PX4_STARTUP_WAIT}s for PX4+Gazebo init...")
        await asyncio.sleep(PX4_STARTUP_WAIT)

        drone = System()
        if not await try_connect(drone):
            raise RuntimeError("Cannot connect to PX4 after 1st boot")

        await drone.param.set_param_int("WAV_GYR_WD_EN", wara)
        print(f"  WAV_GYR_WD_EN = {wara}")
        await drone.param.set_param_int("ATK_COUNTDOWN_MS", atk_countdown_ms)
        print(f"  ATK_COUNTDOWN_MS = {atk_countdown_ms}")

        # Persist param changes (otherwise they're lost on restart)
        await drone.shell.send("param save")
        print("  [Save] Parameters persisted.")
        await asyncio.sleep(1)

        # ============================================================
        # Phase 2: Kill PX4 -> restart  (params take effect)
        # ============================================================
        print("\n[Phase 2] Restarting PX4 to apply reboot params...")
        drone = None  # old connection will be invalid after kill
        kill_px4_session(px4_proc)
        px4_proc = None
        cleanup_processes()

        px4_proc = start_px4()
        print(f"  Waiting {PX4_STARTUP_WAIT}s for PX4+Gazebo init...")
        await asyncio.sleep(PX4_STARTUP_WAIT)

        # ============================================================
        # Phase 3: Set wind
        # ============================================================
        print(f"\n[Phase 3] Setting wind: {wind}...")
        wind_cmd = ['bash', WIND_SCRIPT] + [str(p) for p in WIND_PARAMS[wind]]
        try:
            result = subprocess.run(wind_cmd, capture_output=True, text=True,
                                    timeout=WIND_TIMEOUT,
                                    env={**os.environ, "LD_LIBRARY_PATH": ""})
            if result.returncode != 0:
                print(f"  [WARN] Wind set non-zero: {result.stderr.strip()}")
            print(f"  {result.stdout.strip()}")
        except subprocess.TimeoutExpired:
            print("  [WARN] Wind set timed out, continuing...")

        # ============================================================
        # Phase 4: Connect -> safety init -> fly
        # ============================================================
        print("\n[Phase 4] Flight preparation...")
        drone = System()
        if not await try_connect(drone):
            raise RuntimeError("Cannot connect to PX4 after 2nd boot")

        # --- 4.1 Disable attack FIRST (before anything else) ---
        await drone.param.set_param_int("ATK_APPLY_TYPE", 0)
        print("  [Safety] ATK_APPLY_TYPE = 0")

        # --- 4.2 Load controller (no time pressure: GPS not acquired yet) ---
        print(f"  Loading controller '{controller}'...")
        state_cache = {
            'v':        np.zeros(3),
            'p':        np.zeros(3),
            'q':        np.array([1.0, 0.0, 0.0, 0.0]),
            'pwm':      np.array([0.70581] * 4),
            'real_pwm': np.array([0.70581] * 4),
        }
        ctrl = get_controller(controller, state_cache, wind, altitude=altitude)
        ctrl.results_dir = WARA_RESULTS_DIR

        # --- 4.3 Start telemetry streams ---
        async def _telemetry_pv():
            try:
                async for x in drone.telemetry.position_velocity_ned():
                    state_cache['p'] = np.array([x.position.north_m, x.position.east_m, x.position.down_m])
                    state_cache['v'] = np.array([x.velocity.north_m_s, x.velocity.east_m_s, x.velocity.down_m_s])
            except Exception: pass

        async def _telemetry_att():
            try:
                async for x in drone.telemetry.attitude_quaternion():
                    state_cache['q'] = np.array([x.w, x.x, x.y, x.z])
            except Exception: pass

        async def _telemetry_pwm():
            try:
                async for hud in drone.telemetry.vfr_hud():
                    state_cache['real_pwm'] = np.array([hud.throttle / 100.0] * 4)
            except Exception: pass

        telemetry_tasks = [
            asyncio.ensure_future(_telemetry_pv()),
            asyncio.ensure_future(_telemetry_att()),
            asyncio.ensure_future(_telemetry_pwm()),
        ]

        try:
            await drone.telemetry.set_rate_position_velocity_ned(50.0)
            await drone.telemetry.set_rate_attitude_quaternion(50.0)
        except Exception as e:
            print(f"  [Warning] Cannot set telemetry rate: {e}")

        # --- 4.4 Wait GPS lock ---
        print("  Waiting for GPS lock...")
        if not await wait_for_gps(drone):
            raise RuntimeError("GPS lock timeout")
        print("  GPS lock acquired.")

        # --- 4.5 Offboard + ARM ---
        print("  Starting offboard mode...")
        for _ in range(10):
            await drone.offboard.set_position_velocity_acceleration_ned(
                PositionNedYaw(0.0, 0.0, alt_z, 0.0),
                VelocityNedYaw(0.0, 0.0, 0.0, 0.0),
                AccelerationNed(0.0, 0.0, 0.0))
            await asyncio.sleep(0.05)

        await drone.offboard.start()

        print("  Arming...")
        for _ in range(15):
            try:
                await drone.action.arm()
                break
            except Exception:
                await asyncio.sleep(0.4)
                await drone.offboard.set_position_velocity_acceleration_ned(
                    PositionNedYaw(0.0, 0.0, alt_z, 0.0),
                    VelocityNedYaw(0.0, 0.0, 0.0, 0.0),
                    AccelerationNed(0.0, 0.0, 0.0))

        # --- 4.6 Activate attack (countdown starts now) ---
        _trigger_wall = time.time()  # wall-clock of trigger
        await drone.param.set_param_int("ATK_APPLY_TYPE", 1)
        print(f"  [Attack] ATK_APPLY_TYPE=1  (attack in {atk_countdown_ms/1000:.0f}s)")
        await asyncio.sleep(3)

        # --- 4.7 Flight loop (FLIGHT_DURATION seconds of post-attack data) ---
        total_duration = FLIGHT_DURATION + atk_countdown_ms / 1000
        t_start = time.time()
        attack_time_s = (_trigger_wall + atk_countdown_ms / 1000) - t_start  # CSV-time of actual attack
        print(f"\n  Starting {total_duration:.0f}s flight ({FLIGHT_DURATION:.0f}s post-attack, "
              f"attack @ t={attack_time_s:.1f}s, "
              f"ctrl={controller}, wind={wind}, wara={'ON' if wara else 'OFF'})...")

        while (time.time() - t_start) < total_duration:
            t = time.time() - t_start
            try:
                roll, pitch, yaw, thrust = ctrl.compute(t)
                if ctrl.is_finished:
                    print("  [Mission] All waypoints completed.")
                    break
                await drone.offboard.set_attitude(Attitude(roll, pitch, yaw, thrust))
            except Exception:
                pass
            loop_time = time.time() - t_start - t
            if loop_time < 0.02:
                await asyncio.sleep(0.02 - loop_time)

        actual_duration = time.time() - t_start
        flight_completed = True
        print(f"  Flight finished ({actual_duration:.1f}s).")

    except Exception as e:
        print(f"\n  [ERROR] {e}")
        import traceback; traceback.print_exc()
        actual_duration = time.time() - t_start if 't_start' in dir() else 0.0
        raise

    finally:
        # ============================================================
        # Cleanup block — always runs (even on crash / Ctrl-C)
        # ============================================================
        print("\n[Cleanup] Shutting down safely...")

        # 1. Disable attack (best-effort)
        if drone is not None:
            try:
                await drone.param.set_param_int("ATK_APPLY_TYPE", 0)
                print("  [Safety] ATK_APPLY_TYPE = 0")
            except Exception: pass

        # 2. Land
        if drone is not None:
            try:
                await drone.action.land()
                print("  Land command sent.")
                await asyncio.sleep(3)  # give PX4 time to finalise the ulog
            except Exception: pass

        # 3. Cancel telemetry tasks
        for t in telemetry_tasks:
            t.cancel()

        # 4. Save evaluation CSV
        csv_saved = False
        if ctrl is not None and ctrl.log_data:
            try:
                df = pd.DataFrame(ctrl.log_data)
                df.to_csv(csv_path, index=False)
                print(f"  [Log] Saved {csv_path} ({len(df)} rows)")
                csv_saved = True
            except Exception as e:
                print(f"  [ERROR] CSV save failed: {e}")

        # 5. Kill PX4 — this finalises the ulog file on disk
        kill_px4_session(px4_proc)
        cleanup_processes()

        # 6. Capture flight log (ulog) and save metadata
        status_str = 'ok' if flight_completed else 'crashed'
        dur = actual_duration if 'actual_duration' in dir() else 0.0

        if flight_completed or csv_saved:
            ulog_name = copy_flight_log(ts, controller, wind, ulog_snapshot)
            ctrl_params = ctrl.get_params() if ctrl is not None else {}
            actual_attack = locals().get('attack_time_s', atk_countdown_ms / 1000)
            meta_name = save_experiment_metadata(
                ts, controller, wind, wara, dur,
                csv_path if csv_saved else None, ulog_name,
                altitude=altitude, controller_params=ctrl_params,
                atk_countdown_ms=atk_countdown_ms,
                attack_time_s=actual_attack)
            update_flight_log_index(
                ts, controller, wind, wara, dur,
                ulog_name, meta_name,
                os.path.basename(csv_path) if csv_saved else None,
                status=status_str)

        print("[Cleanup] Done.")


# ============================================================
# CLI entry point
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="WARA experiment — one (controller × wind × wara) condition.")
    parser.add_argument('--exp', type=str, default=None, choices=list(EXPERIMENTS.keys()),
                        help='Experiment name (wind+wara combo)')
    parser.add_argument('--wind', type=str, default=None, choices=list(WIND_PARAMS.keys()),
                        help='Wind condition')
    parser.add_argument('--wara', type=int, default=None, choices=[0, 1],
                        help='WARA gyro recovery (1=ON, 0=OFF)')
    parser.add_argument('--controller', type=str, default=None,
                        choices=ALL_CONTROLLERS,
                        help='Controller (default FCML)')
    parser.add_argument('--all-controllers', action='store_true',
                        help='Run all controllers for the given experiment condition')
    parser.add_argument('--altitude', type=float, default=DEFAULT_FLIGHT_ALTITUDE_M,
                        help=f'Flight altitude in meters (default: {DEFAULT_FLIGHT_ALTITUDE_M})')
    parser.add_argument('--attack-time', type=float, default=7.0,
                        help='Attack trigger time in seconds after start (default: 7.0)')
    parser.add_argument('--rounds', type=int, default=1,
                        help='Number of rounds to repeat the experiment set (default: 1)')

    args = parser.parse_args()

    # ---- Resolve condition ----
    if args.exp:
        exp  = EXPERIMENTS[args.exp]
        wind = exp['wind']
        wara = exp['wara']
    elif args.wind is not None and args.wara is not None:
        wind = args.wind
        wara = args.wara
    else:
        parser.error("Must specify --exp or (--wind + --wara)")

    if args.all_controllers:
        controllers = ALL_CONTROLLERS
    elif args.controller:
        controllers = [args.controller]
    else:
        controllers = ['FCML']

    # ---- Derived parameters ----
    atk_countdown_ms = int(args.attack_time * 1000)
    print(f"  Attack countdown: {atk_countdown_ms}ms (t={args.attack_time}s)")

    # ---- Run ----
    exit_code = 0
    total_ok, total_fail = 0, 0
    multi_round = args.rounds > 1

    for r in range(1, args.rounds + 1):
        if multi_round:
            print(f"\n{'#'*60}")
            print(f"#  ROUND {r}/{args.rounds}")
            print(f"{'#'*60}")

        round_ok, round_fail = 0, 0
        for ctrl in controllers:
            label = f"[{r}/{args.rounds}] " if multi_round else ""
            print(f"\n{'#'*60}")
            print(f"#  {label}Experiment: controller={ctrl}, wind={wind}, wara={wara}")
            print(f"{'#'*60}")

            success = False
            for attempt in range(1, MAX_RETRIES + 1):
                try:
                    asyncio.run(run_experiment(wind, wara, ctrl,
                                               altitude=args.altitude,
                                               atk_countdown_ms=atk_countdown_ms))
                    print(f"\n  [OK] Controller={ctrl} completed successfully.")
                    success = True
                    break
                except Exception as e:
                    print(f"\n  [RETRY] Attempt {attempt}/{MAX_RETRIES} failed: {e}")
                    if attempt < MAX_RETRIES:
                        print("  Retrying in 5s...")
                        time.sleep(5)
                    else:
                        print(f"  [FATAL] All {MAX_RETRIES} attempts failed for {ctrl}.")
                        success = False

            if success:
                round_ok += 1
            else:
                round_fail += 1
                exit_code = 1

        total_ok += round_ok
        total_fail += round_fail

        if multi_round:
            print(f"\n  --- Round {r}/{args.rounds} summary: {round_ok} OK, {round_fail} FAIL ---")

    # Final summary
    if multi_round:
        print(f"\n{'='*60}")
        print(f"  All {args.rounds} rounds done — {total_ok} OK, {total_fail} FAIL")
        print(f"{'='*60}")
    elif args.all_controllers and exit_code == 0:
        print(f"\n{'='*60}")
        print(f"  All {len(controllers)} controllers completed successfully.")
        print(f"{'='*60}")

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
