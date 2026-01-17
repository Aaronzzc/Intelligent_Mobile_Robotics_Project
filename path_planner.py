from __future__ import annotations

"""
In this file, you should implement your own path planning class or function.
Within your implementation, you may call `env.is_collide()` and `env.is_outside()`
to verify whether candidate path points collide with obstacles or exceed the
environment boundaries.

You are required to write the path planning algorithm by yourself. Copying or calling 
any existing path planning algorithms from others is strictly
prohibited. Please avoid using external packages beyond common Python libraries
such as `numpy`, `math`, or `scipy`. If you must use additional packages, you
must clearly explain the reason in your report.
"""
            
"""
Path Planner for Intelligent_Mobile_Robotics_Project

Design goals (for the course rubric):
- Path quality: short, smooth-ish, collision-free
- Runtime: fast in random-cylinder environments
- Innovation: Weighted A* + vectorized collision checking + post-processing (shortcut + rubber-band)

Notes:
- Uses only common libs: numpy, math, heapq, time
- You can still call env.is_outside / env.is_collide, but we accelerate collision tests by
  directly using env.cylinders (Nx4: [cx, cy, h, r]) with NumPy vectorization.
"""

import heapq
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


GridKey = Tuple[int, int, int]


@dataclass
class PlanStats:
    expanded: int = 0
    generated: int = 0
    time_ms: float = 0.0
    path_length: float = 0.0


class FastWeightedAStarPlanner:
    """
    Fast Weighted A* on a 3D grid.
    - 26-neighborhood moves (better path quality than 6-neighborhood)
    - Weighted heuristic for fewer expansions
    - Collision checks are vectorized against env.cylinders
    - Post-processing: shortcut + rubber-band smoothing

    Output path: N x 3 numpy array.
    """

    def __init__(
        self,
        env,
        start: Tuple[float, float, float],
        goal: Tuple[float, float, float],
        step: float = 1.0,
        epsilon: float = 0.20,
        w: float = 1.15,
        max_expand: int = 250_000,
    ):
        self.env = env
        self.start = tuple(start)
        self.goal = tuple(goal)
        self.step = float(step)
        self.epsilon = float(epsilon)
        self.w = float(w)
        self.max_expand = int(max_expand)

        self._cyl = np.array(getattr(env, "cylinders", []), dtype=float)  # [cx, cy, h, r]
        if self._cyl.size == 0:
            self._cyl = self._cyl.reshape(0, 4)

        self._inv = 1.0 / self.step
        self._coll_cache: Dict[GridKey, bool] = {}

        # 26-neighborhood
        self._moves = [(dx, dy, dz)
                       for dx in (-1, 0, 1)
                       for dy in (-1, 0, 1)
                       for dz in (-1, 0, 1)
                       if not (dx == 0 and dy == 0 and dz == 0)]

        self._h0 = self._heuristic(self.start)

    def _to_key(self, p: Tuple[float, float, float]) -> GridKey:
        return (int(round(p[0] * self._inv)), int(round(p[1] * self._inv)), int(round(p[2] * self._inv)))

    def _to_point(self, k: GridKey) -> Tuple[float, float, float]:
        return (k[0] * self.step, k[1] * self.step, k[2] * self.step)

    def _heuristic(self, p: Tuple[float, float, float]) -> float:
        return math.dist(p, self.goal)

    def _inside_bounds_fast(self, p: Tuple[float, float, float]) -> bool:
        x, y, z = p
        return (0.0 <= x <= self.env.env_width) and (0.0 <= y <= self.env.env_length) and (0.0 <= z <= self.env.env_height)

    def _collide_fast(self, p: Tuple[float, float, float]) -> bool:
        if not self._inside_bounds_fast(p):
            return True
        if self._cyl.shape[0] == 0:
            return False

        px, py, pz = p
        cx = self._cyl[:, 0]
        cy = self._cyl[:, 1]
        h = self._cyl[:, 2]
        r = self._cyl[:, 3]

        in_z = (pz >= 0.0) & (pz <= h)
        if not np.any(in_z):
            return False

        dx = px - cx[in_z]
        dy = py - cy[in_z]
        dist2 = dx * dx + dy * dy
        rad = (r[in_z] + self.epsilon)
        return bool(np.any(dist2 <= rad * rad))

    def _is_free(self, p: Tuple[float, float, float]) -> bool:
        k = self._to_key(p)
        if k in self._coll_cache:
            return not self._coll_cache[k]

        collide = self._collide_fast(p)
        if not collide:
            # Robustness: also consult env's API if available
            try:
                if hasattr(self.env, "is_outside") and self.env.is_outside(p):
                    collide = True
                elif hasattr(self.env, "is_collide") and self.env.is_collide(p, epsilon=self.epsilon):
                    collide = True
            except Exception:
                pass

        self._coll_cache[k] = collide
        return not collide

    def _edge_free(self, a: Tuple[float, float, float], b: Tuple[float, float, float]) -> bool:
        ax, ay, az = a
        bx, by, bz = b
        dist = math.dist(a, b)
        if dist < 1e-9:
            return self._is_free(a)

        n = max(2, int(math.ceil(dist / (self.step * 0.5))))
        for i in range(n + 1):
            t = i / n
            p = (ax + (bx - ax) * t, ay + (by - ay) * t, az + (bz - az) * t)
            if not self._is_free(p):
                return False
        return True

    def _reconstruct(self, came: Dict[GridKey, GridKey], last: GridKey) -> np.ndarray:
        rev = [last]
        cur = last
        while cur in came:
            cur = came[cur]
            rev.append(cur)
        rev.reverse()
        return np.array([self._to_point(k) for k in rev], dtype=float)

    def _shortcut(self, path: np.ndarray) -> np.ndarray:
        if path.shape[0] <= 2:
            return path
        out = [tuple(path[0])]
        i = 0
        n = path.shape[0]
        while i < n - 1:
            j = n - 1
            while j > i + 1:
                if self._edge_free(tuple(path[i]), tuple(path[j])):
                    break
                j -= 1
            out.append(tuple(path[j]))
            i = j
        return np.array(out, dtype=float)

    def _rubber_band(self, path: np.ndarray, iters: int = 3) -> np.ndarray:
        if path.shape[0] <= 2:
            return path
        p = path.copy()
        for _ in range(iters):
            changed = False
            for i in range(1, p.shape[0] - 1):
                cand = 0.5 * (p[i - 1] + p[i + 1])
                cand_t = tuple(cand.tolist())
                if self._is_free(cand_t) and self._edge_free(tuple(p[i - 1]), cand_t) and self._edge_free(cand_t, tuple(p[i + 1])):
                    p[i] = cand
                    changed = True
            if not changed:
                break
        return p

    def plan(self) -> Tuple[np.ndarray, PlanStats]:
        t0 = time.perf_counter()

        start_k = self._to_key(self.start)
        goal_k = self._to_key(self.goal)

        stats = PlanStats()

        if not self._is_free(self.start) or not self._is_free(self.goal):
            stats.time_ms = 1000.0 * (time.perf_counter() - t0)
            return np.zeros((0, 3), dtype=float), stats

        g: Dict[GridKey, float] = {start_k: 0.0}
        came: Dict[GridKey, GridKey] = {}

        open_heap: List[Tuple[float, int, GridKey]] = []
        tie = 0

        def weight_for(p: Tuple[float, float, float]) -> float:
            h = self._heuristic(p)
            if self._h0 <= 1e-9:
                return self.w
            ratio = max(0.0, min(1.0, h / self._h0))
            return 1.0 + (self.w - 1.0) * ratio

        start_p = self._to_point(start_k)
        f0 = g[start_k] + weight_for(start_p) * self._heuristic(start_p)
        heapq.heappush(open_heap, (f0, tie, start_k))
        tie += 1

        closed = set()

        while open_heap:
            _, _, cur = heapq.heappop(open_heap)
            if cur in closed:
                continue
            closed.add(cur)
            stats.expanded += 1

            if stats.expanded > self.max_expand:
                break

            if cur == goal_k:
                raw = self._reconstruct(came, cur)
                short = self._shortcut(raw)
                smooth = self._rubber_band(short, iters=3)

                if smooth.shape[0] >= 2:
                    dif = smooth[1:] - smooth[:-1]
                    stats.path_length = float(np.sum(np.linalg.norm(dif, axis=1)))

                stats.time_ms = 1000.0 * (time.perf_counter() - t0)
                return smooth, stats

            cur_p = self._to_point(cur)

            for dx, dy, dz in self._moves:
                nk = (cur[0] + dx, cur[1] + dy, cur[2] + dz)
                np_p = self._to_point(nk)

                if not self._is_free(np_p):
                    continue

                step_cost = math.dist(cur_p, np_p)
                ng = g[cur] + step_cost

                if nk not in g or ng < g[nk]:
                    g[nk] = ng
                    came[nk] = cur
                    w_dyn = weight_for(np_p)
                    nf = ng + w_dyn * self._heuristic(np_p)
                    heapq.heappush(open_heap, (nf, tie, nk))
                    tie += 1
                    stats.generated += 1

        stats.time_ms = 1000.0 * (time.perf_counter() - t0)
        return np.zeros((0, 3), dtype=float), stats


def plan_path(env, start, goal, step: float = 1.0) -> Tuple[np.ndarray, PlanStats]:
    """
    Convenience wrapper.
    Strategy: coarse planning first (fast), fallback to finer resolution if needed (robust).
    """
    p1, s1 = FastWeightedAStarPlanner(env, start, goal, step=step).plan()
    if p1.shape[0] > 0:
        return p1, s1

    p2, s2 = FastWeightedAStarPlanner(env, start, goal, step=0.5, w=1.10, max_expand=400_000).plan()
    return p2, s2











