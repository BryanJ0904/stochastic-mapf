#!/usr/bin/env python3
"""
Monte-Carlo evaluation of MAPF plans under stochastic vertex delays.

Replays a fixed joint plan through an event-driven simulator that mirrors
``RLlibMAPF.step``: ready agents commit to the next planned waypoint, receive
a fresh delay from ``Grid.sample_vertex_delay``, time advances to the next
event, then ready agents move (with conflict resolution).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

Position = Tuple[int, int]
Plan = List[np.ndarray]  # [agent_0 path (T, 2), agent_1 path (T, 2), ...]


def validate_plan(paths: Plan) -> None:
    """
    Verify that ``paths`` matches the expected ``Plan`` format::

        [
            array([[x, y], [x, y], ...]),   # agent 0
            array([[x, y], [x, y], ...]),   # agent 1
            ...
        ]
    """
    if not isinstance(paths, list):
        raise TypeError(
            f"Plan must be a list of np.ndarray, got {type(paths).__name__}. "
            "Use Interface.normalize_paths() on planner output first."
        )
    if not paths:
        raise ValueError("Plan must contain at least one agent path.")

    for i, path in enumerate(paths):
        if not isinstance(path, np.ndarray):
            raise TypeError(
                f"paths[{i}] must be np.ndarray, got {type(path).__name__}."
            )
        if path.ndim != 2 or path.shape[1] != 2:
            raise ValueError(
                f"paths[{i}] must have shape (T, 2), got {path.shape}."
            )
        if len(path) == 0:
            raise ValueError(f"paths[{i}] must contain at least one waypoint.")


def waypoint(path: np.ndarray, index: int) -> Position:
    """Return ``(x, y)`` for a single waypoint row from an agent path."""
    x, y = path[index]
    return int(x), int(y)


@dataclass
class TrialResult:
    success: bool
    conflict: bool
    makespan: float
    soc: float
    compute_time: float
    all_goals_reached: bool
    agent_positions_by_event: List[List[Position]] = field(default_factory=list)

@dataclass
class SimulationRecord:
    simulation_id: int
    starts: List[Position]
    goals: List[Position]
    paths: Optional[Plan]
    trial: TrialResult
    plan_ok: bool

@dataclass
class EvaluationResult:
    num_trials: int
    success_rate: float
    mean_makespan: float
    mean_soc: float
    mean_compute_time: float
    std_makespan: float
    std_soc: float
    trials: List[TrialResult] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"trials={self.num_trials}  "
            f"success_rate={self.success_rate:.3f}  "
            f"makespan={self.mean_makespan:.3f} ± {self.std_makespan:.3f}  "
            f"SOC={self.mean_soc:.3f} ± {self.std_soc:.3f} "
            f"compute time={self.mean_compute_time:.3f} ± {self.mean_compute_time:.3f}"
        )


def aggregate_trials(trials: List[TrialResult]) -> EvaluationResult:
    num_trials = len(trials)
    successes = [t for t in trials if t.success]
    conflicts = [t for t in trials if t.conflict]
    success_rate = len(successes) / num_trials if num_trials else 0.0

    if successes:
        makespans = np.array([t.makespan for t in successes], dtype=np.float64)
        socs = np.array([t.soc for t in successes], dtype=np.float64)
        compute_time = np.array([t.compute_time for t in successes], dtype=np.float64)
        mean_makespan = float(makespans.mean())
        mean_soc = float(socs.mean())
        mean_compute_time = float(compute_time.mean())
        std_makespan = float(makespans.std(ddof=0))
        std_soc = float(socs.std(ddof=0))
    else:
        if conflicts:
            compute_time = np.array([t.compute_time for t in conflicts], dtype=np.float64)
            mean_compute_time = float(compute_time.mean())
        else:
            mean_compute_time = float("inf")
        mean_makespan = float("inf")
        mean_soc = float("inf")
        std_makespan = 0.0
        std_soc = 0.0

    return EvaluationResult(
        num_trials=num_trials,
        success_rate=success_rate,
        mean_makespan=mean_makespan,
        mean_soc=mean_soc,
        mean_compute_time=mean_compute_time,
        std_makespan=std_makespan,
        std_soc=std_soc,
        trials=trials,
    )


def detect_conflicts(
    old_pos: Sequence[Position],
    new_pos: Sequence[Position],
) -> List[Tuple[int, int]]:
    """Vertex and edge (swap) conflicts between proposed moves."""
    conflicts: List[Tuple[int, int]] = []
    n = len(new_pos)

    for i in range(n):
        for j in range(i + 1, n):
            if new_pos[i] == new_pos[j]:
                conflicts.append((i, j))

    for i in range(n):
        for j in range(i + 1, n):
            if old_pos[i] == new_pos[j] and old_pos[j] == new_pos[i]:
                conflicts.append((i, j))

    return conflicts

def simulate_once(
    grid,
    starts: Sequence[Position],
    goals: Sequence[Position],
    paths: Plan,
    max_action: int = 100,
    compute_time: float = 0
) -> TrialResult:
    """
    Run one stochastic replay of a joint plan.

    Parameters
    ----------
    grid : stt_mapf.grid.Grid
        Environment providing bounds, obstacles, and ``sample_vertex_delay``.
    starts, goals : sequences of (x, y)
        Agent start and goal coordinates for this instance.
    paths : Plan
        List of per-agent paths, each a ``(T, 2)`` ndarray.
    max_action : int
        Maximum committed actions per agent (episode limit).
    """
    num_agents = len(paths)
    if num_agents != len(starts) or num_agents != len(goals):
        raise ValueError(
            f"Agent count mismatch: {num_agents} paths, "
            f"{len(starts)} starts, {len(goals)} goals."
        )

    static_obstacles = {
        (int(o[0]), int(o[1])) for o in grid.static_obstacles
    }

    agent_positions: List[Position] = [tuple(starts[i]) for i in range(num_agents)]
    agent_goals: List[Position] = [tuple(goals[i]) for i in range(num_agents)]
    target_positions: List[Position] = list(agent_positions)
    agent_positions_by_event = [
        [list(coord)] for coord in starts
    ]
    remaining_delay = [0.0] * num_agents
    action_count = [0] * num_agents
    path_idx = [1] * num_agents
    reached_goal = [False] * num_agents
    arrival_time = [None] * num_agents

    traverse_time = 1.0
    sim_time = 0.0
    conflict_occurred = False

    while not all(reached_goal) and not all(c >= max_action for c in action_count) and not conflict_occurred:
        for i in range(num_agents):
            if (
                remaining_delay[i] <= 0
                and action_count[i] < max_action
                and not reached_goal[i]
            ):
                if path_idx[i] < len(paths[i]):
                    target_positions[i] = waypoint(paths[i], path_idx[i])
                else:
                    target_positions[i] = agent_positions[i]

                path_idx[i] += 1
                action_count[i] += 1
                remaining_delay[i] = traverse_time + grid.sample_vertex_delay(
                    np.array(agent_positions[i], dtype=np.int32)
                )

        active_delays = [
            remaining_delay[i]
            for i in range(num_agents)
            if action_count[i] < max_action and not reached_goal[i]
        ]
        if not active_delays:
            break

        dt = min(active_delays)
        sim_time += dt

        for i in range(num_agents):
            if action_count[i] < max_action and not reached_goal[i]:
                remaining_delay[i] = max(0.0, remaining_delay[i] - dt)

        ready = [
            i
            for i in range(num_agents)
            if remaining_delay[i] <= 0 and action_count[i] <= max_action
        ]

        old_pos = list(agent_positions)
        new_pos = list(agent_positions)

        for i in ready:
            if not reached_goal[i]:
                new_pos[i] = target_positions[i]

        for i in range(num_agents):
            x, y = new_pos[i]
            if (
                x < grid.minx
                or x > grid.maxx
                or y < grid.miny
                or y > grid.maxy
                or (x, y) in static_obstacles
            ):
                conflict_occurred = True
                print(
                    f"Invalid: agent {i} out of bounds"
                )

        conflicts = detect_conflicts(old_pos, new_pos)
        if conflicts:
            conflict_occurred = True
            i, j = conflicts[0]
            print(
                f"Conflict detected at time {sim_time:.2f} between agents {i} and {j}: "
                f"A{i} {old_pos[i]}->{new_pos[i]}, A{j} {old_pos[j]}->{new_pos[j]}"
            )

        agent_positions = new_pos
        for i in range(num_agents):
            agent_positions_by_event[i].append(list(new_pos[i]))
            if not reached_goal[i] and agent_positions[i] == agent_goals[i]:
                reached_goal[i] = True
                arrival_time[i] = sim_time

    all_goals_reached = all(reached_goal)
    success = all_goals_reached and not conflict_occurred

    if all_goals_reached:
        makespan = max(t for t in arrival_time if t is not None)
        soc = sum(t for t in arrival_time if t is not None)
    else:
        makespan = float("inf")
        soc = float("inf")

    return TrialResult(
        success=success,
        conflict=conflict_occurred,
        makespan=makespan,
        soc=soc,
        compute_time=compute_time,
        all_goals_reached=all_goals_reached,
        agent_positions_by_event=agent_positions_by_event
    )


def failed_trial() -> TrialResult:
    return TrialResult(
        success=False,
        conflict=False,
        makespan=float("inf"),
        soc=float("inf"),
        compute_time=float("inf"),
        all_goals_reached=False,
    )


def evaluate_solution(
    grid,
    paths: Plan,
    starts: Sequence[Position],
    goals: Sequence[Position],
    num_trials: int = 1,
    max_action: int = 100,
    compute_time: float = 0,
    seed: Optional[int] = None
) -> EvaluationResult:
    """
    Monte-Carlo evaluation over ``num_trials`` stochastic delay samples
    for a single fixed start/goal instance and joint plan.
    """
    validate_plan(paths)
    if len(paths) != len(starts) or len(paths) != len(goals):
        raise ValueError(
            f"Agent count mismatch: {len(paths)} paths, "
            f"{len(starts)} starts, {len(goals)} goals."
        )

    if seed is not None:
        np.random.seed(seed)

    trials: List[TrialResult] = []
    for _ in range(num_trials):
        trials.append(
            simulate_once(
                grid=grid,
                starts=starts,
                goals=goals,
                paths=paths,
                max_action=max_action,
                compute_time=compute_time
            )
        )

    return aggregate_trials(trials)
