#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import asyncio
import numpy as np
import pandas as pd
import argparse
import math
import torch
import torch.nn as nn
import subprocess
import signal
import shutil
import glob
from mavsdk import System
from mavsdk.offboard import PositionNedYaw, VelocityNedYaw, AccelerationNed, Attitude
import time
from datetime import datetime
import warnings

from scripts.offline.models import PhiNet
from scripts.missions.virtual_navigator import VirtualWaypointNavigator
from scripts.missions.kinematic_smoother import KinematicSmoother

from config import FCML_MODEL_PATH, NF_MODEL_PATH, EVAL_RESULTS_DIR, NORMAL_EVAL_DIR, CHECKPOINTS_DIR, DEFAULT_FLIGHT_ALTITUDE_M, PX4_DIR

NOTRIPLET_MODEL_PATH = os.path.join(CHECKPOINTS_DIR, "notriplet.pth")
warnings.filterwarnings("ignore", category=UserWarning)
torch.set_default_dtype(torch.float64)

# ================== Wind & Experiment Configuration ==================
WIND_PARAMS = {
    'nowind':     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    '35wind':     [4.2, 0.0, 0.0, 0.0, 0.0, 0.0],
    '70wind':     [8.5, 0.0, 0.0, 0.0, 0.0, 0.0],
    '70p20sint':  [8.5, 0.0, 0.0, 2.4, 0.0, 0.0],
    '100wind':    [12.1, 0.0, 0.0, 0.0, 0.0, 0.0],
}

ALL_CONTROLLERS = ['Baseline', 'INDI', 'L1', 'Neural-Fly', 'FCML', 'NoTriplet']

WIND_SCRIPT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'set_wind.sh'))


def set_wind(wind_key):
    """Publish wind parameters to Gazebo via set_wind.sh."""
    if wind_key not in WIND_PARAMS:
        print(f"  [WARN] Unknown wind key '{wind_key}', skipping wind set.")
        return
    wind_cmd = ['bash', WIND_SCRIPT] + [str(p) for p in WIND_PARAMS[wind_key]]
    try:
        result = subprocess.run(wind_cmd, capture_output=True, text=True,
                                timeout=10, env={**os.environ, "LD_LIBRARY_PATH": ""})
        if result.returncode != 0:
            print(f"  [WARN] set_wind non-zero exit: {result.stderr.strip()}")
        else:
            print(f"  [Wind] {wind_key} -> {result.stdout.strip()}")
    except subprocess.TimeoutExpired:
        print(f"  [WARN] set_wind timed out, continuing...")
    except FileNotFoundError:
        print(f"  [WARN] set_wind.sh not found at {WIND_SCRIPT}, skipping.")


# ================== PX4 Process Management ==================

PX4_STARTUP_WAIT = 10  # seconds for PX4 + Gazebo to initialise


def cleanup_processes():
    """Kill stale PX4 / Gazebo / MAVSDK processes."""
    for name in ['px4', 'gzserver', 'gzclient', 'mavsdk_server']:
        subprocess.run(['pkill', '-9', name],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ros_log = os.path.expanduser('~/.ros/log')
    if os.path.isdir(ros_log):
        shutil.rmtree(ros_log, ignore_errors=True)
    for p in glob.glob(os.path.expanduser('~/.gazebo/client-*')):
        shutil.rmtree(p, ignore_errors=True)
    time.sleep(3)


def start_px4():
    """Launch PX4 SITL + Gazebo (windy world).  Returns Popen handle."""
    env = os.environ.copy()
    env['HEADLESS'] = '1'
    proc = subprocess.Popen(
        ['make', 'px4_sitl', 'gazebo-classic_iris__windy'],
        cwd=PX4_DIR, env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    return proc


def kill_px4_session(proc=None):
    """Kill PX4 process group, then pkill stragglers."""
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass
    for name in ['px4', 'gzserver', 'gzclient', 'mavsdk_server']:
        subprocess.run(['pkill', '-9', name],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ================== Controller Base Class ==================
class BaseOffboardControl:
    def __init__(self, state_cache, controller_type, wind_condition, altitude=None, results_dir=None):
        if altitude is None:
            altitude = DEFAULT_FLIGHT_ALTITUDE_M
        self.altitude = altitude

        self.controller_type = controller_type
        self.wind_condition = wind_condition
        self.state_cache = state_cache
        self.results_dir = results_dir or EVAL_RESULTS_DIR
        os.makedirs(self.results_dir, exist_ok=True)

        self.dt = 0.02
        self.MASS = 1.5
        self.g = 9.8066
        self.HOVER_THR = 0.70581
        self.FORCE_SCALE = 6.0

        self.prev_vel = np.zeros(3)
        self.acc_filt = np.zeros(3)
        self.EMA_ALPHA = 0.2 # Reverted to 0.2 to minimize delay for Neural Networks in dynamic wind

        self.log_data = []
        self.printed_times = set()

        # Unified PD gains across all methods
        self.Kp = np.array([5.0, 5.0, 5.0])
        self.Kd = np.array([3.5, 3.5, 3.5])
        self.Ki = np.array([0.2, 0.2, 0.2])

        self.pos_err_int = np.zeros(3)

        self.navigator = VirtualWaypointNavigator(num_points=150, acceptance_radius=0.45,
                                                   total_time=90.0, altitude=altitude)
        self.smoother = KinematicSmoother(p_init=np.array([0.0, 0.0, -altitude]))
        self.is_finished = False

    def get_attitude_thrust(self, a_des, yaw_des=0.0):
        # Target acceleration vector formulation
        f_sp = a_des - np.array([0.0, 0.0, self.g])
        T = np.linalg.norm(f_sp)
        if T < 0.01: return 0.0, 0.0, yaw_des, 0.0

        z_b = -f_sp / T
        x_c = np.array([math.cos(yaw_des), math.sin(yaw_des), 0.0])
        y_b = np.cross(z_b, x_c)
        if np.linalg.norm(y_b) < 1e-6:
            y_b = np.array([-math.sin(yaw_des), math.cos(yaw_des), 0.0])
        else:
            y_b /= np.linalg.norm(y_b)
        x_b = np.cross(y_b, z_b)

        pitch = math.asin(np.clip(-x_b[2], -1.0, 1.0))
        roll = math.atan2(y_b[2], z_b[2])
        yaw = math.atan2(x_b[1], x_b[0])
        thrust_norm = np.clip((T / self.g) * self.HOVER_THR, 0.0, 1.0)
        return math.degrees(roll), math.degrees(pitch), math.degrees(yaw), thrust_norm

    def get_acc(self, cv):
        """EMA-filtered acceleration estimate for minimal phase delay."""
        self.acc_filt = (1.0 - self.EMA_ALPHA) * self.acc_filt + self.EMA_ALPHA * ((cv - self.prev_vel) / self.dt)
        self.prev_vel = cv.copy()
        return self.acc_filt

    def compute(self, t):
        cp = self.state_cache['p']
        cv = self.state_cache['v']
        cq = self.state_cache['q']
        cpwm = self.state_cache['pwm']

        target_p, finished = self.navigator.get_raw_waypoint(cp, t)
        if finished: self.is_finished = True

        pref, vref, aref = self.smoother.update(target_p, self.dt)

        pe = pref - cp
        ve = vref - cv
        self.pos_err_int += pe * self.dt

        # Integral clip limit: limit / Ki[0] = 2.0/0.2 = ±10
        limit = 2.0 if self.controller_type == 'Baseline' else 3.0
        self.pos_err_int = np.clip(self.pos_err_int, -limit / self.Ki[0], limit / self.Ki[0])

        # Disturbance estimation
        ac_meas = self.get_acc(cv)
        pwm_mean = np.clip(np.mean(cpwm), 0.0, 1.0)
        thrust_mag = (pwm_mean / self.HOVER_THR) * self.MASS * self.g
        w, x, y, z = cq
        t_world = np.array([[1-2*y*y-2*z*z, 2*x*y-2*z*w, 2*x*z+2*y*w],
                            [2*x*y+2*z*w, 1-2*x*x-2*z*z, 2*y*z-2*x*w],
                            [2*x*z-2*y*w, 2*y*z+2*x*w, 1-2*x*x-2*y*y]]) @ np.array([0, 0, -thrust_mag])
        a_thrust_kinematic = t_world / self.MASS + np.array([0, 0, self.g])
        a_ext_wind = ac_meas - a_thrust_kinematic

        a_pid, a_comp, a_comp_raw, extras = self.compute_control(cp, cv, cq, pe, ve, a_ext_wind, a_thrust_kinematic, pref, vref, aref, pwm_mean)

        a_des = a_pid + aref - a_comp
        roll_d, pitch_d, yaw_d, thrust_norm = self.get_attitude_thrust(a_des, yaw_des=0.0)

        self.state_cache['pwm'] = np.array([thrust_norm]*4)

        # Logging
        f_est_record = self.get_logged_force(a_comp_raw)
        entry = {
            'time': t, 'p_x': cp[0], 'p_y': cp[1], 'p_z': cp[2],
            'pos_err_x': pe[0], 'pos_err_y': pe[1], 'pos_err_z': pe[2],
            'vel_err_x': ve[0], 'vel_err_y': ve[1], 'vel_err_z': ve[2],
            'a_pid_x': a_pid[0], 'a_pid_y': a_pid[1], 'a_pid_z': a_pid[2],
            'aref_x': aref[0], 'aref_y': aref[1], 'aref_z': aref[2],
            'f_true_x': a_ext_wind[0]*self.MASS,
            'f_true_y': a_ext_wind[1]*self.MASS,
            'f_true_z': a_ext_wind[2]*self.MASS,
            'f_est_x': f_est_record[0],
            'f_est_y': f_est_record[1],
            'f_est_z': f_est_record[2],
            'v_x': cv[0], 'v_y': cv[1], 'v_z': cv[2],
            'q_w': w, 'q_x': x, 'q_y': y, 'q_z': z,
            'pwm_1': cpwm[0], 'pwm_2': cpwm[1], 'pwm_3': cpwm[2], 'pwm_4': cpwm[3]
        }
        if extras:
            entry.update(extras)
        self.log_data.append(entry)

        elapsed = int(t)
        if elapsed % 15 == 0 and elapsed not in self.printed_times:
            print(f"    ... [{self.controller_type}] Tracking (T={elapsed}s/90s) ...")
            self.printed_times.add(elapsed)

        return roll_d, pitch_d, yaw_d, thrust_norm

    def compute_control(self, cp, cv, cq, pe, ve, a_ext_wind, a_thrust_kinematic, pref, vref, aref, pwm_mean):
        raise NotImplementedError

    def get_logged_force(self, a_comp_raw):
        return a_comp_raw * self.MASS

    def get_params(self):
        """Return controller-specific parameters for experiment metadata."""
        return {
            'dt': str(self.dt),
            'force_scale': str(self.FORCE_SCALE),
            'ema_alpha': str(self.EMA_ALPHA),
        }

    def save_data(self, timestamp=None):
        if not self.log_data: return
        df = pd.DataFrame(self.log_data)
        wind_dir = os.path.join(self.results_dir, self.wind_condition)
        os.makedirs(wind_dir, exist_ok=True)
        ts = timestamp or datetime.now().strftime('%Y%m%d_%H%M%S')
        csv_name = f"{ts}_{self.controller_type}_{self.wind_condition}.csv"
        csv_path = os.path.join(wind_dir, csv_name)
        df.to_csv(csv_path, index=False)
        print(f"  [Log] Saved {os.path.join(self.wind_condition, csv_name)}")


# ================== Subclass Controllers ==================

class BaselineController(BaseOffboardControl):
    def __init__(self, state_cache, wind_condition, altitude=None, results_dir=None):
        super().__init__(state_cache, 'Baseline', wind_condition, altitude=altitude, results_dir=results_dir)

    def compute_control(self, cp, cv, cq, pe, ve, a_ext_wind, a_thrust_kinematic, pref, vref, aref, pwm_mean):
        # Baseline: Ki integral included in a_pid, a_comp = 0
        a_pid = self.Kp * pe + self.Ki * self.pos_err_int + self.Kd * ve
        return a_pid, np.zeros(3), np.zeros(3), {}

    def get_logged_force(self, a_comp_raw):
        return self.Ki * self.pos_err_int * self.MASS


class INDIController(BaseOffboardControl):
    def __init__(self, state_cache, wind_condition, altitude=None, results_dir=None):
        super().__init__(state_cache, 'INDI', wind_condition, altitude=altitude, results_dir=results_dir)
        self.tau_indi = 0.60  
        self.a_ext_wind_indi = np.zeros(3)
        self.a_comp_indi = np.zeros(3)

    def compute_control(self, cp, cv, cq, pe, ve, a_ext_wind, a_thrust_kinematic, pref, vref, aref, pwm_mean):
        a_pid = self.Kp * pe + self.Kd * ve
        
        self.a_ext_wind_indi = 0.95 * self.a_ext_wind_indi + 0.05 * a_ext_wind
        
        wind_norm = np.linalg.norm(self.a_ext_wind_indi)
        if wind_norm > 0.6:
            effective_wind = self.a_ext_wind_indi * ((wind_norm - 0.6) / wind_norm)
        else:
            effective_wind = np.zeros(3)
            
        alpha_indi = self.dt / (self.tau_indi + self.dt)
        self.a_comp_indi = (1 - alpha_indi) * self.a_comp_indi + alpha_indi * effective_wind
        
        self.a_comp_indi = np.clip(self.a_comp_indi, -8.0, 8.0)

        extras = {
            'a_ext_wind_indi_x': self.a_ext_wind_indi[0],
            'a_ext_wind_indi_y': self.a_ext_wind_indi[1],
            'a_ext_wind_indi_z': self.a_ext_wind_indi[2],
        }
        return a_pid, self.a_comp_indi, self.a_comp_indi, extras

    def get_params(self):
        p = super().get_params()
        p.update({'tau_indi': str(self.tau_indi)})
        return p


class L1Controller(BaseOffboardControl):
    def __init__(self, state_cache, wind_condition, altitude=None, results_dir=None):
        super().__init__(state_cache, 'L1', wind_condition, altitude=altitude, results_dir=results_dir)
        # L1 Adaptive parameter tuning
        self.omega_L1 = 2 * np.pi * 0.4
        self.Am_L1 = np.diag([5.0, 5.0, 5.0])
        self.Gamma_L1 = 0.4 
        self.v_hat = np.zeros(3)
        self.a_dist_hat = np.zeros(3)
        self.a_comp_l1 = np.zeros(3)

    def compute_control(self, cp, cv, cq, pe, ve, a_ext_wind, a_thrust_kinematic, pref, vref, aref, pwm_mean):
        a_pid = self.Kp * pe + self.Kd * ve
        v_tilde = self.v_hat - cv
        self.v_hat += (a_thrust_kinematic + self.a_dist_hat - self.Am_L1.dot(v_tilde)) * self.dt
        self.a_dist_hat += (-self.Gamma_L1 * v_tilde) * self.dt
        alpha_L1 = self.dt * self.omega_L1 / (1 + self.dt * self.omega_L1)
        self.a_comp_l1 = (1 - alpha_L1) * self.a_comp_l1 + alpha_L1 * self.a_dist_hat
        extras = {
            'v_tilde_x': v_tilde[0], 'v_tilde_y': v_tilde[1], 'v_tilde_z': v_tilde[2],
        }
        return a_pid, self.a_comp_l1, self.a_dist_hat, extras

    def get_params(self):
        p = super().get_params()
        p.update({
            'omega_L1': str(self.omega_L1),
            'Am_L1_diag': str(self.Am_L1[0, 0]),
            'Gamma_L1': str(self.Gamma_L1),
        })
        return p


class LearningController(BaseOffboardControl):
    """Learning Controller for Neural-Fly and FCML.
    Loads model weights and uses controller-specific hyperparameters.
    """
    def __init__(self, state_cache, controller_type, wind_condition, ckpt_path, altitude=None, results_dir=None):
        super().__init__(state_cache, controller_type, wind_condition, altitude=altitude, results_dir=results_dir)
        self.ckpt_path = ckpt_path
        self.device = torch.device("cpu")

        # Unified PD gains are inherited from BaseOffboardControl

        # Unified backbone: PhiNet structure must be consistent across all methods
        self.num_basis = 8
        self.model = PhiNet(input_dim=11, basis_dim=self.num_basis).to(self.device)

        # Robust loading: handles .pth and Lightning .ckpt
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            if 'model_state_dict' in ckpt:
                raw_sd = ckpt['model_state_dict']
            elif 'state_dict' in ckpt:
                raw_sd = ckpt['state_dict']
            else:
                raw_sd = ckpt
            
            state_dict = {}
            for k, v in raw_sd.items():
                if k.startswith('backbone.'):
                    state_dict[k.replace('backbone.', '', 1)] = v
                elif k.startswith('phi_net.'):
                    state_dict[k.replace('phi_net.', '', 1)] = v
                elif k.startswith('discriminator.'):
                    pass
                else:
                    state_dict[k] = v
                    
            self.model.load_state_dict(state_dict, strict=False)
            print(f"  [Model] Loaded {controller_type} weights from {os.path.basename(ckpt_path)}")
        else:
            print(f"  [WARNING] {controller_type} checkpoint not found: {ckpt_path}. Using random weights.")
        self.model.eval()

        self.a_hat = torch.zeros(self.num_basis, 3, dtype=torch.float64).to(self.device)
        self.P_cov = torch.eye(self.num_basis, dtype=torch.float64).to(self.device) * 1.0
        self.last_pwm = np.array([self.HOVER_THR] * 4)
        self.a_ext_wind_target = np.zeros(3)
        self.a_comp_nn_ema = np.zeros(3)
        self.LAMBDA_DAMP = 0.0

        # Per-controller hyperparameters (Tuned for steady-state learning with FROZEN P_cov)
        # Because P_cov is frozen, R_GAIN acts as the inverse of the effective learning rate.
        if controller_type in ('FCML', 'NoTriplet'):
            # FCML tuned parameters.
            # Partial EMA filters are key: they balance phase lag vs noise exactly right.
            self.R_GAIN = 1.0        
            self.INTENT_LAMBDA = 1.5  
            self.TRACK_WEIGHT = 0.65   
            self.TARGET_ALPHA = 1.0   
            self.OUTPUT_ALPHA = 1.0  
            self.LAMBDA_DAMP = 0.005
        elif controller_type == 'Neural-Fly':
            # Neural-Fly parameters tuned to follow the same clean strategy but slightly less aggressive.
            self.R_GAIN = 5.0        
            self.INTENT_LAMBDA = 1.2  
            self.TRACK_WEIGHT = 0.50  
            self.TARGET_ALPHA = 1.0  
            self.OUTPUT_ALPHA = 1.0  

    def compute_control(self, cp, cv, cq, pe, ve, a_ext_wind, a_thrust_kinematic, pref, vref, aref, pwm_mean):
        a_pid = self.Kp * pe + self.Kd * ve

        # Fix: Use cpwm (continuous commanded PWM) instead of slow telemetry vfr_hud to prevent step-function outputs
        current_pwm = self.state_cache['pwm']
        pwm_arr = np.array(self.last_pwm)
        pwm_norm = pwm_arr if np.min(pwm_arr) < -0.9 else pwm_arr * 2.0 - 1.0
        state_tensor = torch.tensor(np.concatenate([cv, cq, pwm_norm]), dtype=torch.float64).unsqueeze(0).to(self.device)
        with torch.no_grad():
            phi = self.model(state_tensor)
        self.last_pwm = current_pwm

        self.a_ext_wind_target = (1.0 - self.TARGET_ALPHA) * self.a_ext_wind_target + self.TARGET_ALPHA * a_ext_wind
        y_f = self.MASS * self.a_ext_wind_target
        y_n = torch.tensor(y_f / self.FORCE_SCALE, dtype=torch.float64).unsqueeze(0).to(self.device)

        # Error sign convention: current - reference
        err_p = cp - pref
        err_v = cv - vref
        s_err = err_v + self.INTENT_LAMBDA * err_p
        s_tensor = torch.tensor(np.array([s_err[0], s_err[1], s_err[2]]), dtype=torch.float64).unsqueeze(0).to(self.device)

        phi_t = phi.t()
        pred_error = y_n - torch.mm(phi, self.a_hat)
        term_pred = torch.mm(self.P_cov, phi_t) * (1.0 / self.R_GAIN) * pred_error
        term_track = torch.mm(self.P_cov, phi_t) * s_tensor * self.TRACK_WEIGHT

        phi_norm_sq = torch.sum(phi**2).item()
        norm_factor = 1.0 / (1.0 + 0.05 * phi_norm_sq)

        adaptive_rate = (term_pred + term_track) * norm_factor - self.LAMBDA_DAMP * self.a_hat

        # Covariance matrix P update (Equation 9 from Neural-Fly paper)
        # We FREEZE P_cov at identity to prevent it from decaying to 0 and freezing the adaptation!
        # This guarantees stable and continuous learning rate throughout the 90-second flight.
        P_dot = torch.zeros_like(self.P_cov)

        if pwm_mean > 0.85:
            adaptive_rate = torch.zeros_like(adaptive_rate)
            P_dot = torch.zeros_like(P_dot)

        self.a_hat = self.a_hat + adaptive_rate * self.dt
        # self.P_cov = self.P_cov + P_dot * self.dt  # FROZEN

        norm_a_hat = torch.norm(self.a_hat).item()
        if norm_a_hat > 30.0:
            self.a_hat = self.a_hat * (30.0 / norm_a_hat)

        a_comp_raw = (torch.mm(phi, self.a_hat).cpu().numpy()[0] * self.FORCE_SCALE) / self.MASS
        acc_norm = np.linalg.norm(a_comp_raw)
        if acc_norm > 15.0:
            a_comp_raw = a_comp_raw * (15.0 / acc_norm)

        self.a_comp_nn_ema = (1.0 - self.OUTPUT_ALPHA) * self.a_comp_nn_ema + self.OUTPUT_ALPHA * a_comp_raw
        pred_err_np = pred_error.cpu().numpy()[0]
        extras = {
            'pred_err_x': pred_err_np[0], 'pred_err_y': pred_err_np[1], 'pred_err_z': pred_err_np[2],
            'a_hat_norm': norm_a_hat,
        }
        return a_pid, self.a_comp_nn_ema, a_comp_raw, extras

    def get_params(self):
        p = super().get_params()
        p.update({
            'R_GAIN': str(self.R_GAIN),
            'INTENT_LAMBDA': str(self.INTENT_LAMBDA),
            'TRACK_WEIGHT': str(self.TRACK_WEIGHT),
            'TARGET_ALPHA': str(self.TARGET_ALPHA),
            'OUTPUT_ALPHA': str(self.OUTPUT_ALPHA),
            'LAMBDA_DAMP': str(self.LAMBDA_DAMP),
            'num_basis': str(self.num_basis),
            'model_path': os.path.basename(self.ckpt_path),
        })
        return p


def get_controller(controller_type, state_cache, wind_condition, model_path_override=None, altitude=None, results_dir=None):
    if controller_type == 'Baseline': return BaselineController(state_cache, wind_condition, altitude=altitude, results_dir=results_dir)
    elif controller_type == 'INDI': return INDIController(state_cache, wind_condition, altitude=altitude, results_dir=results_dir)
    elif controller_type == 'L1': return L1Controller(state_cache, wind_condition, altitude=altitude, results_dir=results_dir)
    elif controller_type == 'Neural-Fly': return LearningController(state_cache, 'Neural-Fly', wind_condition, NF_MODEL_PATH, altitude=altitude, results_dir=results_dir)
    elif controller_type == 'FCML': return LearningController(state_cache, 'FCML', wind_condition, FCML_MODEL_PATH, altitude=altitude, results_dir=results_dir)
    elif controller_type == 'NoTriplet':
        path = model_path_override or NOTRIPLET_MODEL_PATH
        return LearningController(state_cache, 'NoTriplet', wind_condition, path, altitude=altitude, results_dir=results_dir)
    else: raise ValueError(f"Unknown controller: {controller_type}")


# ================== MAVSDK Helpers ==================

CONNECT_TIMEOUT = 20.0
GPS_TIMEOUT     = 20.0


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


# ================== MAVSDK Flight Routine ==================

async def run_single(controller, wind, results_dir, round_idx=1,
                     model_path=None, altitude=None, manage_px4=True):
    """Run a single 90-second flight with its own PX4 lifecycle.

    Following wara_mission's pattern: start PX4 -> set wind -> connect ->
    telemetry -> GPS -> offboard -> arm -> fly -> land -> save -> kill PX4.
    Returns True on success, False on failure.
    """
    if altitude is None:
        altitude = DEFAULT_FLIGHT_ALTITUDE_M

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    alt_z = -altitude  # NED: negative = up

    # All variables referenced in finally must be defined before try
    px4_proc        = None
    drone           = None
    ctrl            = None
    telemetry_tasks = []
    success         = False

    print(f"\n{'─'*50}")
    print(f"  [{ts}] {controller} / {wind} / round {round_idx}")
    print(f"{'─'*50}")

    try:
        # ---- Phase 1: Start PX4 ----
        if manage_px4:
            print("[Phase 1] Starting PX4 SITL...")
            cleanup_processes()
            px4_proc = start_px4()
            print(f"  Waiting {PX4_STARTUP_WAIT}s for PX4 + Gazebo init...")
            await asyncio.sleep(PX4_STARTUP_WAIT)

        # ---- Phase 2: Set wind ----
        if manage_px4:
            print(f"[Phase 2] Setting wind: {wind}")
            set_wind(wind)

        # ---- Phase 3: Connect + prepare ----
        print("[Phase 3] Connecting to PX4...")
        drone = System()
        if not await try_connect(drone):
            raise RuntimeError("Cannot connect to PX4")

        # --- Telemetry streams ---
        sc = {'v': np.zeros(3), 'p': np.zeros(3), 'q': np.array([1.0, 0, 0, 0]),
              'pwm': np.array([0.70581]*4), 'real_pwm': np.array([0.70581]*4)}

        async def _telemetry_pv():
            try:
                async for x in drone.telemetry.position_velocity_ned():
                    sc['p'] = np.array([x.position.north_m, x.position.east_m, x.position.down_m])
                    sc['v'] = np.array([x.velocity.north_m_s, x.velocity.east_m_s, x.velocity.down_m_s])
            except Exception: pass
        async def _telemetry_att():
            try:
                async for x in drone.telemetry.attitude_quaternion():
                    sc['q'] = np.array([x.w, x.x, x.y, x.z])
            except Exception: pass
        async def _telemetry_pwm():
            try:
                async for hud in drone.telemetry.vfr_hud():
                    sc['real_pwm'] = np.array([hud.throttle / 100.0] * 4)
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

        # --- Load controller ---
        print(f"  Loading controller '{controller}'...")
        ctrl = get_controller(controller, sc, wind,
                              model_path_override=model_path,
                              altitude=altitude,
                              results_dir=results_dir)

        # --- Wait GPS lock ---
        print("  Waiting for GPS lock...")
        if not await wait_for_gps(drone):
            raise RuntimeError("GPS lock timeout")
        print("  GPS lock acquired.")

        # ---- Phase 4: Offboard + ARM + Fly ----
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
        await asyncio.sleep(3)

        print(f"  Starting 90s flight: ctrl={controller}, wind={wind}...")
        t_start = time.time()

        while (time.time() - t_start) < 90.0:
            now = time.time()
            roll_d, pitch_d, yaw_d, thrust_norm = ctrl.compute(now - t_start)
            if ctrl.is_finished:
                print("  [Mission] All waypoints completed.")
                break
            try:
                await drone.offboard.set_attitude(
                    Attitude(roll_d, pitch_d, yaw_d, thrust_norm))
            except Exception:
                pass
            elapsed = time.time() - now
            if elapsed < 0.02:
                await asyncio.sleep(0.02 - elapsed)

        success = True
        print(f"  Flight finished ({time.time() - t_start:.1f}s).")

    except Exception as e:
        print(f"\n  [ERROR] {e}")
        import traceback; traceback.print_exc()

    finally:
        # --- Save data ---
        if ctrl is not None:
            ctrl.save_data(timestamp=ts)

        # --- Cancel telemetry ---
        for t in telemetry_tasks:
            t.cancel()

        # --- Land ---
        if drone is not None:
            try:
                await drone.action.land()
                await asyncio.sleep(3)  # give PX4 time to finalise
            except Exception:
                pass

        # --- Kill PX4 ---
        if px4_proc is not None:
            kill_px4_session(px4_proc)
            cleanup_processes()

    return success


# ================== CLI & Orchestration ==================

def main():
    parser = argparse.ArgumentParser(
        description="Online mission compare — single or batch flights across "
                    "controllers × wind conditions.  Each flight manages its "
                    "own PX4 SITL lifecycle (start → fly → kill).")

    # Controller selection
    parser.add_argument('--controllers', type=str, nargs='+',
                        choices=ALL_CONTROLLERS,
                        help='One or more controllers (e.g. --controllers FCML INDI)')
    parser.add_argument('--all-controllers', action='store_true',
                        help='Run all 6 controllers')

    # Wind selection
    parser.add_argument('--winds', type=str, nargs='+',
                        choices=list(WIND_PARAMS.keys()),
                        help='One or more wind conditions (e.g. --winds 70wind 100wind)')
    parser.add_argument('--all-winds', action='store_true',
                        help='Run all 5 wind conditions')

    # Other options
    parser.add_argument('--rounds', type=int, default=1,
                        help='Repeat each combination N times (default: 1)')
    parser.add_argument('--model_path', type=str, default=None,
                        help='Override checkpoint path (for NoTriplet / ablation)')
    parser.add_argument('--altitude', type=float, default=DEFAULT_FLIGHT_ALTITUDE_M,
                        help=f'Flight altitude in meters (default: {DEFAULT_FLIGHT_ALTITUDE_M})')
    parser.add_argument('--results-dir', type=str, default=NORMAL_EVAL_DIR,
                        help=f'Root output directory (default: results/evaluation/normal)')
    parser.add_argument('--no-manage-px4', action='store_true',
                        help='Do not start/stop PX4 (PX4 is already running externally)')

    args = parser.parse_args()

    # ---- Resolve controller list ----
    if args.all_controllers:
        controllers = list(ALL_CONTROLLERS)
    elif args.controllers:
        controllers = args.controllers
    else:
        parser.error("Must specify --controllers or --all-controllers")

    # ---- Resolve wind list ----
    if args.all_winds:
        winds = list(WIND_PARAMS.keys())
    elif args.winds:
        winds = args.winds
    else:
        parser.error("Must specify --winds or --all-winds")

    results_dir = args.results_dir
    os.makedirs(results_dir, exist_ok=True)

    # ---- Summary ----
    total_flights = len(winds) * len(controllers) * args.rounds
    manage_px4 = not args.no_manage_px4
    print(f"\n{'='*60}")
    print(f"  Batch experiment: {len(winds)} wind(s) × {len(controllers)} "
          f"controller(s) × {args.rounds} round(s) = {total_flights} flight(s)")
    print(f"  PX4 management: {'auto' if manage_px4 else 'manual (--no-manage-px4)'}")
    print(f"  Output dir: {results_dir}")
    print(f"{'='*60}")

    # ---- Orchestration loop ----
    ok_count, fail_count = 0, 0
    try:
        for wind in winds:
            for controller in controllers:
                for r in range(1, args.rounds + 1):
                    success = asyncio.run(
                        run_single(controller, wind, results_dir,
                                   round_idx=r,
                                   model_path=args.model_path,
                                   altitude=args.altitude,
                                   manage_px4=manage_px4))

                    if success:
                        ok_count += 1
                    else:
                        fail_count += 1

    except KeyboardInterrupt:
        print(f"\n\n  [ABORT] Interrupted by user.")
        # Best-effort cleanup on Ctrl-C
        cleanup_processes()

    # ---- Final summary ----
    print(f"\n{'='*60}")
    print(f"  Done: {ok_count} OK, {fail_count} FAIL  (of {total_flights} total)")
    print(f"  Results saved under: {results_dir}")
    print(f"{'='*60}")

    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())