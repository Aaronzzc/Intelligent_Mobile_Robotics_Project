from flight_environment import FlightEnvironment
from path_planner import plan_path
from trajectory_generator import generate_trajectory, plot_trajectory

import numpy as np

# 固定随机数种子，确保结果可复现
np.random.seed(0)


def main():

    env = FlightEnvironment(50)
    start = (1, 2, 0)
    goal = (18, 18, 3)

    # ---------------- Path Planning ----------------
    path, stats = plan_path(env, start, goal, step=1.0)

    if path.shape[0] == 0:
        print("[Planner] Failed to find a path.")
        return

    print(
        f"[Planner] points={path.shape[0]} | length={stats.path_length:.3f} m | "
        f"expanded={stats.expanded} | generated={stats.generated} | time={stats.time_ms:.2f} ms"
    )

    # Figure 1: 3D obstacles + path
    env.plot_cylinders(path)

    # ---------------- Trajectory Generation ----------------
    traj, t = generate_trajectory(path, speed=1.0, points_per_meter=25.0)

    # Figure 2: x(t), y(t), z(t) + discrete path points
    plot_trajectory(traj, t, path)


if __name__ == "__main__":
    main()
