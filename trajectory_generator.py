from __future__ import annotations

"""
In this file, you should implement your trajectory generation class or function.
Your method must generate a smooth 3-axis trajectory (x(t), y(t), z(t)) that 
passes through all the previously computed path points. A positional deviation 
up to 0.1 m from each path point is allowed.

You should output the generated trajectory and visualize it. The figure must
contain three subplots showing x, y, and z, respectively, with time t (in seconds)
as the horizontal axis. Additionally, you must plot the original discrete path 
points on the same figure for comparison.

You are expected to write the implementation yourself. Do NOT copy or reuse any 
existing trajectory generation code from others. Avoid using external packages 
beyond general scientific libraries such as numpy, math, or scipy. If you decide 
to use additional packages, you must clearly explain the reason in your report.
"""
"""
Trajectory generator for Intelligent_Mobile_Robotics_Project

- Centripetal Catmull-Rom spline (alpha=0.5) -> less overshoot
- Arc-length proportional time parameterization -> more natural motion
- Required plotting: x(t), y(t), z(t) with discrete path points overlaid

Dependencies: numpy, math, matplotlib
"""

import math
from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt


def _centripetal_params(P: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    t = np.zeros(P.shape[0], dtype=float)
    for i in range(1, P.shape[0]):
        d = np.linalg.norm(P[i] - P[i - 1])
        t[i] = t[i - 1] + (d ** alpha)
    return t


def _catmull_rom_segment(P0, P1, P2, P3, t0, t1, t2, t3, t: np.ndarray) -> np.ndarray:
    def lerp(A, B, ta, tb, tt):
        if abs(tb - ta) < 1e-12:
            return A
        w = (tt - ta) / (tb - ta)
        return (1.0 - w) * A + w * B

    A1 = np.array([lerp(P0, P1, t0, t1, tt) for tt in t])
    A2 = np.array([lerp(P1, P2, t1, t2, tt) for tt in t])
    A3 = np.array([lerp(P2, P3, t2, t3, tt) for tt in t])

    B1 = np.array([lerp(A1[i], A2[i], t0, t2, t[i]) for i in range(t.shape[0])])
    B2 = np.array([lerp(A2[i], A3[i], t1, t3, t[i]) for i in range(t.shape[0])])

    C = np.array([lerp(B1[i], B2[i], t1, t2, t[i]) for i in range(t.shape[0])])
    return C


def generate_trajectory(path: np.ndarray, speed: float = 1.0, points_per_meter: float = 25.0) -> Tuple[np.ndarray, np.ndarray]:
    path = np.asarray(path, dtype=float)
    if path.shape[0] == 0:
        return np.zeros((0, 3)), np.zeros((0,))
    if path.shape[0] == 1:
        return path.copy(), np.array([0.0])

    P = path
    P_pad = np.vstack([P[0], P, P[-1]])
    t_pad = _centripetal_params(P_pad, alpha=0.5)

    samples = [P[0].copy()]
    times = [0.0]

    total_len = 0.0
    last = P[0].copy()

    for i in range(1, P_pad.shape[0] - 2):
        P0, P1, P2, P3 = P_pad[i - 1], P_pad[i], P_pad[i + 1], P_pad[i + 2]
        tt0, tt1, tt2, tt3 = t_pad[i - 1], t_pad[i], t_pad[i + 1], t_pad[i + 2]

        seg_len = float(np.linalg.norm(P2 - P1))
        k = max(8, int(math.ceil(seg_len * points_per_meter)))
        t_seg = np.linspace(tt1, tt2, k, endpoint=True)

        C = _catmull_rom_segment(P0, P1, P2, P3, tt0, tt1, tt2, tt3, t_seg)

        for j in range(1, C.shape[0]):
            p = C[j]
            dl = float(np.linalg.norm(p - last))
            total_len += dl
            times.append(total_len / max(1e-6, speed))
            samples.append(p)
            last = p

    traj = np.array(samples, dtype=float)
    t = np.array(times, dtype=float)
    return traj, t


def plot_trajectory(traj: np.ndarray, t: np.ndarray, path: np.ndarray):
    traj = np.asarray(traj, dtype=float)
    t = np.asarray(t, dtype=float)
    path = np.asarray(path, dtype=float)

    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    labels = ["x (m)", "y (m)", "z (m)"]

    for k in range(3):
        axes[k].plot(t, traj[:, k], linewidth=2)
        if path.shape[0] > 0:
            idx = np.argmin(np.linalg.norm(traj[:, None, :] - path[None, :, :], axis=2), axis=0)
            axes[k].scatter(t[idx], path[:, k], s=18)
        axes[k].set_ylabel(labels[k])
        axes[k].grid(True)

    axes[-1].set_xlabel("t (s)")
    fig.tight_layout()
    plt.show()

