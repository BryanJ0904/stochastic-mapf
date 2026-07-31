#!/usr/bin/env python3

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
import time

BASE_SEED = 42

class Interface:
    def __init__(self, scenario_path: str):
        self.scenario = self.load_scenario(scenario_path)
        self.scenario_name = scenario_path.split("/")[-1].split(".")[0]
        args = self.scenario["env_args"]

        self.grid_size = args["grid_size"]
        self.robot_radius = args["robot_radius"]
        self.n_v = args["n_v"]
        self.lambda_v = args["lambda_v"]

        self.starts: List[Tuple[int, int]] = []
        self.goals: List[Tuple[int, int]] = []

        self.static_obstacles = [tuple(p) for p in args["static_obstacles"]]
        self.total_agents = 3

        # Build grid
        self.n = self.compute_grid_dimension()
        self.occupancy = self.build_occupancy_grid()
        self._max_agents = 50

        # Visual params
        self.cell_px = 15
        self.margin = 40
        self.info_bar_h = 60

        self.canvas_w = self.margin * 2 + self.n * self.cell_px
        self.canvas_h = self.margin * 2 + self.n * self.cell_px + self.info_bar_h

        # Paths (self.paths = active rendering; each planner stores its own result)
        self.stt_cbs_paths = None
        self.mappo_paths = None
        self.dec_mcts_paths = None
        self.dec_mcgs_paths = None
        self.paths: List[np.ndarray] = []
        self.paths_by_event: List[np.ndarray] = []
        self.method_compute_time: float = 0
        self.agent_colors = self.assign_colors(self.total_agents)
        self.max_steps = 0

    # ------------------------------------------------------------
    # Scenario loading
    # ------------------------------------------------------------
    @staticmethod
    def load_scenario(path: str) -> Dict:
        with open(path, "r") as f:
            return yaml.load(f, Loader=yaml.FullLoader)

    def compute_grid_dimension(self) -> int:
        max_coord = 0
        for p in self.static_obstacles:
            max_coord = max(max_coord, p[0], p[1])
        return max_coord + 1

    def get_free_cells(self) -> List[Tuple[int, int]]:
        cells = []
        for y in range(self.n):
            for x in range(self.n):
                if self.occupancy[y, x] == 0:
                    cells.append((x, y))
        return cells

    def sample_random_instance(self, seed: Optional[int] = None) -> None:
        """Sample random starts and goals on free cells for ``self.total_agents`` agents."""
        rng = np.random.default_rng(seed)
        free = self.get_free_cells()
        need = 2 * self.total_agents
        if len(free) < need:
            raise ValueError(
                f"Not enough free cells for {self.total_agents} agents "
                f"(need {need}, have {len(free)})."
            )
        idx = rng.choice(len(free), size=need, replace=False)
        chosen = [free[i] for i in idx]
        self.starts = list(chosen[: self.total_agents])
        self.goals = list(chosen[self.total_agents :])
        self.agent_colors = self.assign_colors(self.total_agents)

    def build_occupancy_grid(self) -> np.ndarray:
        grid = np.zeros((self.n, self.n), dtype=np.uint8)
        for (x, y) in self.static_obstacles:
            if 0 <= x < self.n and 0 <= y < self.n:
                grid[y, x] = 1
        return grid

    # ------------------------------------------------------------
    # Path handling
    # ------------------------------------------------------------
    @staticmethod
    def normalize_paths(paths: List) -> List[np.ndarray]:
        normalized = []
        for p in paths:
            arr = np.array(p, dtype=int)
            if arr.ndim != 2 or arr.shape[1] != 2:
                raise ValueError(f"Invalid path shape: {arr.shape}. Expected (T, 2).")
            normalized.append(arr)
        return normalized

    def _failed_paths(self) -> List[np.ndarray]:
        return [np.array([s], dtype=int) for s in self.starts]

    _PATH_SOURCES = {
        "stt_cbs": "stt_cbs_paths",
        "mappo": "mappo_paths",
        # "dec_mcts": "dec_mcts_paths",
        "dec_mcgs": "dec_mcgs_paths",
    }

    _PLANNER_MENU = [
        ("stt_cbs", "STT-CBS", "plan_with_stt_cbs", True),
        ("mappo", "MAPPO", "plan_with_mappo_model", False),
        # ("dec_mcts", "Dec-MCTS", "plan_with_dec_mcts", True),
        ("dec_mcgs", "Dec-MCGS", "plan_with_dec_mcgs", True),
    ]

    def get_paths(self, source: str) -> Optional[List[np.ndarray]]:
        attr = self._PATH_SOURCES.get(source)
        if attr is None:
            return None
        return getattr(self, attr)

    def path_statistics(self, paths: Optional[List[np.ndarray]] = None) -> Dict:
        if paths is None:
            paths = self.paths
        if not paths or not self.starts:
            return {}

        lengths = [len(p) for p in paths]
        return {
            "agents": len(paths),
            "lengths": lengths,
            "max_length": max(lengths),
            "sum_length": sum(lengths),
            "at_goal": [
                i < len(self.goals) and tuple(p[-1]) == self.goals[i]
                for i, p in enumerate(paths)
            ],
        }

    # ------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------
    @staticmethod
    def assign_colors(num: int) -> Dict[int, Tuple[int, int, int]]:
        def color(i):
            x = hash(str(i + 42))
            return (x & 0xFF, (x >> 8) & 0xFF, (x >> 16) & 0xFF)

        return {i: color(i) for i in range(num)}

    def cell_top_left(self, x: int, y: int) -> Tuple[int, int]:
        return self.margin + x * self.cell_px, self.margin + y * self.cell_px

    def cell_center(self, x: int, y: int) -> Tuple[int, int]:
        px, py = self.cell_top_left(x, y)
        return px + self.cell_px // 2, py + self.cell_px // 2

    def draw_grid(self, frame: np.ndarray) -> None:
        for y in range(self.n):
            for x in range(self.n):
                if self.occupancy[y, x] == 1:
                    tl = self.cell_top_left(x, y)
                    br = (tl[0] + self.cell_px, tl[1] + self.cell_px)
                    cv2.rectangle(frame, tl, br, (80, 80, 80), -1)

        for i in range(self.n + 1):
            x = self.margin + i * self.cell_px
            y = self.margin + i * self.cell_px

            cv2.line(frame, (x, self.margin),
                     (x, self.margin + self.n * self.cell_px), (200, 200, 200), 1)

            cv2.line(frame, (self.margin, y),
                     (self.margin + self.n * self.cell_px, y), (200, 200, 200), 1)

    def draw_starts_goals(self, frame: np.ndarray) -> None:
        if not self.starts:
            return
        for i, (x, y) in enumerate(self.starts):
            if i >= len(self.agent_colors):
                break
            cv2.circle(frame, self.cell_center(x, y),
                       max(3, self.cell_px // 6),
                       self.agent_colors[i], -1)

        for i, (x, y) in enumerate(self.goals):
            if i >= len(self.agent_colors):
                break
            tl = self.cell_top_left(x, y)
            pad = max(3, self.cell_px // 5)
            p0 = (tl[0] + pad, tl[1] + pad)
            p1 = (tl[0] + self.cell_px - pad, tl[1] + self.cell_px - pad)
            cv2.rectangle(frame, p0, p1, self.agent_colors[i], 2)

    def draw_agent_paths(self, frame: np.ndarray, upto_step: int) -> None:
        for i, path in enumerate(self.paths_by_event):
            last = min(upto_step, len(path) - 1)
            for t in range(last + 1):
                x, y = path[t]
                cv2.circle(frame, self.cell_center(x, y),
                           max(2, self.cell_px // 8),
                           self.agent_colors[i], -1)

    def draw_agents(self, frame: np.ndarray, step: int) -> None:
        for i, path in enumerate(self.paths_by_event):
            idx = min(step, len(path) - 1)
            x, y = path[idx]
            center = self.cell_center(x, y)

            cv2.circle(frame, center,
                       max(6, self.cell_px // 3),
                       self.agent_colors[i], 2)

            cv2.putText(frame, str(i),
                        (center[0] - 8, center[1] + 6),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, self.agent_colors[i], 1)

    def draw_info(self, frame: np.ndarray, step: int) -> None:
        text = f"Step: {step}/{max(0, self.max_steps - 1)}"
        cv2.putText(frame, text,
                    (self.margin, self.canvas_h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (50, 50, 50), 2)

    def render_grid_frame(self, step: int) -> np.ndarray:
        frame = np.ones((self.canvas_h, self.canvas_w, 3), dtype=np.uint8) * 255
        self.draw_grid(frame)
        self.draw_starts_goals(frame)
        self.draw_agent_paths(frame, step)
        self.draw_agents(frame, step)
        return frame

    def render_frame(self, step: int) -> np.ndarray:
        return self.render_grid_frame(step)

    @staticmethod
    def _sidebar_text(frame: np.ndarray, text: str, x: int, y: int,
                      scale: float = 0.45, color=(40, 40, 40), thickness: int = 1) -> int:
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thickness, cv2.LINE_AA)
        return y + int(18 * scale / 0.45)

    def _draw_sidebar(self, frame: np.ndarray, *, active_source: Optional[str],
                      sim_index: int, total_sims: int, eval_started: bool,
                      eval_complete: bool, step: int, planning: bool,
                      eval_result, current_trial) -> None:
        sidebar_w = getattr(self, "_sidebar_w", 340)
        x0 = self.canvas_w
        h = frame.shape[0]
        cv2.rectangle(frame, (x0, 0), (x0 + sidebar_w, h), (245, 245, 245), -1)
        cv2.line(frame, (x0, 0), (x0, h), (180, 180, 180), 1)

        x = x0 + 14
        y = 28
        y = self._sidebar_text(frame, "MAPF Evaluator", x, y, scale=0.62, thickness=2)
        y += 6

        y = self._sidebar_text(frame, "Method  [1/2/3]", x, y, scale=0.48, color=(90, 90, 90))
        for idx, (source, label, _, _) in enumerate(self._PLANNER_MENU, start=1):
            selected = source == active_source
            bg = (220, 235, 255) if selected else (255, 255, 255)
            cv2.rectangle(frame, (x, y - 14), (x0 + sidebar_w - 14, y + 6), bg, -1)
            marker = ">" if selected else " "
            color = (20, 80, 180) if selected else (50, 50, 50)
            y = self._sidebar_text(frame, f"{marker} {idx}. {label}", x + 4, y, scale=0.46, color=color)
        y += 4

        y = self._sidebar_text(frame, f"Agents: {self.total_agents}  (slider)", x, y, scale=0.46)
        y += 6

        if not active_source:
            y = self._sidebar_text(frame, "Select a method to begin", x, y, scale=0.44, color=(180, 90, 20))
        elif not eval_started:
            y = self._sidebar_text(frame, "Press s to start evaluation", x, y, scale=0.44, color=(180, 90, 20))
        elif eval_complete:
            y = self._sidebar_text(frame, "Evaluation complete", x, y, scale=0.48, color=(30, 120, 60))
        else:
            y = self._sidebar_text(
                frame, f"Simulation {sim_index + 1} / {total_sims}", x, y, scale=0.52, color=(30, 80, 160)
            )
        y += 4

        if eval_started and not eval_complete:
            y = self._sidebar_text(frame, "Space -> next simulation", x, y, scale=0.42, color=(100, 100, 100))

        y = self._sidebar_text(frame, "Timeline", x, y, scale=0.48, color=(90, 90, 90))
        max_step = max(0, self.max_steps - 1)
        y = self._sidebar_text(frame, f"Event {step} / {max_step}", x, y, scale=0.50)
        bar_w = sidebar_w - 28
        bar_y = y
        cv2.rectangle(frame, (x, bar_y), (x + bar_w, bar_y + 10), (210, 210, 210), -1)
        if max_step > 0:
            fill = int(bar_w * step / max_step)
            cv2.rectangle(frame, (x, bar_y), (x + fill, bar_y + 10), (80, 140, 220), -1)
        y = bar_y + 22

        if planning:
            y = self._sidebar_text(frame, "Planning...", x, y, scale=0.46, color=(180, 90, 20))
        y += 4

        y = self._sidebar_text(frame, "Current trial", x, y, scale=0.48, color=(90, 90, 90))
        if current_trial is not None:
            y = self._sidebar_text(
                frame, f"Success: {'yes' if current_trial.success else 'no'}", x, y, scale=0.44
            )
            y = self._sidebar_text(
                frame, f"Conflict: {'yes' if current_trial.conflict else 'no'}", x, y, scale=0.44
            )
            if current_trial.success:
                y = self._sidebar_text(frame, f"Makespan: {current_trial.makespan:.2f}", x, y, scale=0.40)
                y = self._sidebar_text(frame, f"SOC: {current_trial.soc:.2f}", x, y, scale=0.40)
        else:
            y = self._sidebar_text(frame, "—", x, y, scale=0.44, color=(120, 120, 120))
        y += 6

        y = self._sidebar_text(frame, "Aggregate", x, y, scale=0.48, color=(90, 90, 90))
        if eval_result is not None and eval_result.num_trials > 0:
            done = eval_result.num_trials
            y = self._sidebar_text(frame, f"Completed: {done}/{total_sims}", x, y, scale=0.44)
            y = self._sidebar_text(frame, f"Success: {eval_result.success_rate:.1%}", x, y, scale=0.44)
            if eval_result.success_rate > 0:
                y = self._sidebar_text(
                    frame,
                    f"Makespan: {eval_result.mean_makespan:.2f} +/- {eval_result.std_makespan:.2f}",
                    x, y, scale=0.40,
                )
                y = self._sidebar_text(
                    frame,
                    f"SOC: {eval_result.mean_soc:.2f} +/- {eval_result.std_soc:.2f}",
                    x, y, scale=0.40,
                )
        else:
            y = self._sidebar_text(frame, "No results yet", x, y, scale=0.44, color=(120, 120, 120))
        y += 10

        y = self._sidebar_text(frame, "Controls", x, y, scale=0.48, color=(90, 90, 90))
        help_lines = [
            "Agents slider  set agent count",
            "1/2/3          select method",
            "s              start evaluation",
            "Space          next simulation",
            "Event slider   scrub timeline",
            "Left/Right     prev / next event",
            "PgUp/Dn        jump +/-5 events",
            "Home/End       first / last event",
            "q              quit",
        ]
        for line in help_lines:
            y = self._sidebar_text(frame, line, x, y, scale=0.38, color=(100, 100, 100))

    def render_ui_frame(self, step: int, *, active_source: Optional[str],
                        sim_index: int, total_sims: int, eval_started: bool,
                        eval_complete: bool, planning: bool,
                        eval_result, current_trial) -> np.ndarray:
        grid = self.render_grid_frame(step)
        sidebar_w = getattr(self, "_sidebar_w", 340)
        ui = np.ones((grid.shape[0], grid.shape[1] + sidebar_w, 3), dtype=np.uint8) * 255
        ui[:, :grid.shape[1]] = grid
        self._draw_sidebar(
            ui, active_source=active_source, sim_index=sim_index,
            total_sims=total_sims, eval_started=eval_started,
            eval_complete=eval_complete, step=step, planning=planning,
            eval_result=eval_result, current_trial=current_trial,
        )
        return ui

    # ------------------------------------------------------------
    # Planner
    # ------------------------------------------------------------
    def plan_with_stt_cbs(self, grid):
        from stt_cbs.planner import Planner as STTCBSPlanner

        start_time = time.perf_counter()
        print("Start planning...")

        planner = STTCBSPlanner(grid=grid)
        paths = planner.plan(self.starts, self.goals, epsilon=0.01, debug=False)

        end_time = time.perf_counter()

        print(f"Planning end after {end_time - start_time:.3f} seconds.")

        self.stt_cbs_paths = self.normalize_paths(paths)
        self.method_compute_time = end_time - start_time

    def plan_with_mappo_model(self):
        from marllib import marl
        from marllib.mapf.mapf import RLlibMAPF, Evaluate
        from marllib.envs.base_env import ENV_REGISTRY

        # register new env
        ENV_REGISTRY["mapf"] = RLlibMAPF
        # initialize env
        # env = marl.make_env(
        #     environment_name="mapf-open",
        #     map_name="open"
        # )
        # env = marl.make_env(
        #     environment_name="mapf-warehouse",
        #     map_name="warehouse"
        # )
        env = marl.make_env(
            environment_name="mapf-maze",
            map_name="maze"
        )
        # pick mappo algorithms
        # customize model
        mappo = marl.algos.mappo(hyperparam_source="mapf")
        model = marl.build_model(env, mappo, {"core_arch": "mlp", "encode_layer": "128-256"})

        start_time = time.perf_counter()
        print("Start planning...")

        paths = Evaluate.render_paths(
            env,
            model,
            # restore_path={
            #     "params_path": r"C:\Users\Lenovo\Documents\PyCharm\mapf\marllib\mapf\exp_results\mappo_mlp_open\MAPPOTrainer_mapf_open_7b303_00000_0_2026-06-17_13-55-10\params.json",
            #     "model_path": r"C:\Users\Lenovo\Documents\PyCharm\mapf\marllib\mapf\exp_results\mappo_mlp_open\MAPPOTrainer_mapf_open_7b303_00000_0_2026-06-17_13-55-10\checkpoint_000200\checkpoint-200"
            # },
            # restore_path={
            #     "params_path": r"C:\Users\Lenovo\Documents\PyCharm\mapf\marllib\mapf\exp_results\mappo_mlp_warehouse\MAPPOTrainer_mapf_warehouse_b60ab_00000_0_2026-06-16_16-21-10\params.json",
            #     "model_path": r"C:\Users\Lenovo\Documents\PyCharm\mapf\marllib\mapf\exp_results\mappo_mlp_warehouse\MAPPOTrainer_mapf_warehouse_b60ab_00000_0_2026-06-16_16-21-10\checkpoint_000160\checkpoint-160"
            # },
            restore_path={
                "params_path": r"C:\Users\Lenovo\Documents\PyCharm\mapf\marllib\mapf\exp_results\mappo_mlp_maze\MAPPOTrainer_mapf_maze_cf0ad_00000_0_2026-06-17_06-19-23\params.json",
                "model_path": r"C:\Users\Lenovo\Documents\PyCharm\mapf\marllib\mapf\exp_results\mappo_mlp_maze\MAPPOTrainer_mapf_maze_cf0ad_00000_0_2026-06-17_06-19-23\checkpoint_000200\checkpoint-200"
            },
            starts=self.starts,
            goals=self.goals,
            local_mode=True,
            num_workers=0
        )

        end_time = time.perf_counter()

        print(f"Planning end after {end_time - start_time:.3f} seconds.")

        self.mappo_paths = self.normalize_paths(paths)
        self.method_compute_time = end_time - start_time

    @staticmethod
    def _mcgs_search_agent(agent_id, state, iterationLimit):
        from mcgs.mcgs import mcgs

        """Helper function for parallel MCGS search"""
        start = time.perf_counter()
        action_path = mcgs(iterationLimit=iterationLimit).search(state)
        end = time.perf_counter()
        return agent_id, action_path, end - start

    def plan_with_dec_mcgs(self, grid):
        from mcgs.mapf import MAPFState, DecMAPFState
        from concurrent.futures import ProcessPoolExecutor
        import os

        start_time = time.perf_counter()
        print("Start planning...")

        grid.interface.starts = self.starts
        grid.interface.goals = self.goals
        total_agents = len(grid.interface.starts)

        global_state = MAPFState(grid=grid)
        agent_states = {}
        for curr_agent in range(total_agents):
            agent_states[curr_agent] = DecMAPFState(global_state=global_state, player=curr_agent)

        paths = {agent_id: [tuple(state.agent_position)] for agent_id, state in agent_states.items()}

        with ProcessPoolExecutor(max_workers=min(total_agents, os.cpu_count() - 1)) as executor:
            futures = [
                executor.submit(self._mcgs_search_agent, agent_id, agent_states[agent_id], 1000)
                for agent_id in range(total_agents)
            ]

            for future in futures:
                agent_id, action_path, elapsed_time = future.result()
                # print(f"Agent {agent_id} finished in {elapsed_time:.3f} seconds.")

                pos = list(agent_states[agent_id].agent_position)
                paths[agent_id].append(tuple(pos))

                for action in action_path:
                    pos[0] += action.x
                    pos[1] += action.y
                    paths[agent_id].append(tuple(pos))

        path_list = [paths[i] for i in range(total_agents)]
        paths_array = np.array(path_list, dtype=object)
        end_time = time.perf_counter()

        print(f"Planning end after {end_time - start_time:.3f} seconds.")
        self.dec_mcgs_paths = self.normalize_paths(path_list)
        self.method_compute_time = end_time - start_time
        return paths_array

    @staticmethod
    def _mcts_search_agent(agent_id, state, iterationLimit):
        from mcts.mcts import mcts

        """Helper function for parallel MCTS search"""
        start = time.perf_counter()
        action_path = mcts(iterationLimit=iterationLimit).search(state)
        end = time.perf_counter()
        return agent_id, action_path, end - start

    def plan_with_dec_mcts(self, grid):
        from mcts.mapf import MAPFState, DecMAPFState
        from concurrent.futures import ProcessPoolExecutor
        import os

        start_time = time.perf_counter()
        print("Start planning...")

        grid.interface.starts = self.starts
        grid.interface.goals = self.goals
        total_agents = len(grid.interface.starts)

        global_state = MAPFState(grid=grid)
        agent_states = {}
        for curr_agent in range(total_agents):
            agent_states[curr_agent] = DecMAPFState(global_state=global_state, player=curr_agent)

        paths = {agent_id: [tuple(state.agent_position)] for agent_id, state in agent_states.items()}

        with ProcessPoolExecutor(max_workers=min(total_agents, os.cpu_count() - 1)) as executor:
            futures = [
                executor.submit(self._mcts_search_agent, agent_id, agent_states[agent_id], 1000)
                for agent_id in range(total_agents)
            ]

            for future in futures:
                agent_id, action_path, elapsed_time = future.result()
                # print(f"Agent {agent_id} finished in {elapsed_time:.3f} seconds.")

                pos = list(agent_states[agent_id].agent_position)
                paths[agent_id].append(tuple(pos))

                for action in action_path:
                    pos[0] += action.x
                    pos[1] += action.y
                    paths[agent_id].append(tuple(pos))

        path_list = [paths[i] for i in range(total_agents)]
        paths_array = np.array(path_list, dtype=object)
        end_time = time.perf_counter()

        print(f"Planning end after {end_time - start_time:.3f} seconds.")

        self.dec_mcts_paths = self.normalize_paths(path_list)
        self.method_compute_time = end_time - start_time
        return paths_array

    def plan_with_source(self, grid, source: str) -> bool:
        """Plan using current starts/goals; store result under ``source``."""
        entry = next((e for e in self._PLANNER_MENU if e[0] == source), None)
        if entry is None:
            raise ValueError(f"Unknown planner source: {source}")
        _, _, method_name, needs_grid = entry
        if needs_grid and grid is None:
            raise ValueError(f"Planner '{source}' requires a Grid instance.")

        method = getattr(self, method_name)
        if needs_grid:
            method(grid)
        else:
            method()
        paths = self.get_paths(source)
        if not paths:
            return False
        self.paths = paths
        return True

    # def evaluate_campaign(self, grid, source: str, num_trials: int = 100,
    #                       seed: Optional[int] = None, verbose: bool = True):
    #     """Run ``num_trials`` simulations with random starts/goals and aggregate stats."""
    #     from visualization.evaluate import aggregate_trials
    #
    #     rng = np.random.default_rng(seed)
    #     simulations = []
    #     for i in range(num_trials):
    #         record = self.run_simulation(
    #             grid, source, i, seed=int(rng.integers(0, 2**31 - 1)),
    #         )
    #         simulations.append(record)
    #         if verbose:
    #             print(f"[eval] simulation {i + 1}/{num_trials}  success={record.trial.success}")
    #
    #     trials = [s.trial for s in simulations]
    #     result = aggregate_trials(trials)
    #     result.simulations = simulations
    #     if verbose:
    #         print(f"[eval] {result.summary()}")
    #     return result

    def evaluate_paths(self, grid, paths: List[np.ndarray] = None, source: str = None,
                       starts: List[Tuple[int, int]] = None,
                       goals: List[Tuple[int, int]] = None,
                       num_trials: int = 1, seed=None, verbose: bool = True):
        from visualization.evaluate import evaluate_solution

        eval_paths = paths
        if eval_paths is None and source is not None:
            eval_paths = self.get_paths(source)
        if eval_paths is None and self.paths:
            eval_paths = self.paths

        eval_starts = starts if starts is not None else list(self.starts)
        eval_goals = goals if goals is not None else list(self.goals)
        has_fixed_instance = bool(eval_starts and eval_goals)

        # Campaign mode: sample random starts/goals per simulation
        # if not has_fixed_instance:
        #     campaign_source = source or "stt_cbs"
        #     return self.evaluate_campaign(
        #         grid, source=campaign_source, num_trials=num_trials,
        #         seed=seed, verbose=verbose,
        #     )

        if eval_paths is None:
            raise ValueError(
                "paths must be set before evaluation (plan first, pass paths=, or use source=)."
            )
        if not eval_starts or not eval_goals:
            raise ValueError("starts and goals must be set before evaluation.")

        result = evaluate_solution(
            grid, eval_paths, eval_starts, eval_goals,
            num_trials=num_trials, compute_time=self.method_compute_time, seed=seed
        )

        if verbose:
            print(f"[eval] {result.summary()}")
        return result

    def run_simulation(self, grid, source: str, simulation_id: int,
                       seed: Optional[int] = None):
        """Sample random instance, plan, and evaluate with one stochastic replay."""
        from visualization.evaluate import SimulationRecord, failed_trial

        self.sample_random_instance(seed=seed)
        starts = list(self.starts)
        goals = list(self.goals)
        plan_ok = False
        paths = None
        trial = failed_trial()

        try:
            plan_ok = self.plan_with_source(grid, source)

            paths = list(self.paths) if self.paths else None
            if plan_ok and paths:
                result = self.evaluate_paths(
                    grid, paths=paths, starts=starts, goals=goals,
                    num_trials=1, verbose=True,
                )
                trial = result.trials[0]
                paths_by_event = trial.agent_positions_by_event
                self.paths_by_event = self.normalize_paths(paths_by_event)
                self.max_steps = max(len(p) for p in self.paths_by_event) if self.paths_by_event else 0
            elif paths:
                self.paths_by_event = self.normalize_paths(paths)
                self.max_steps = max(len(p) for p in self.paths_by_event)
            else:
                self.paths = self._failed_paths()
                self.paths_by_event = self.normalize_paths(self.paths)
                self.max_steps = 1
        except Exception as exc:
            print(f"[exception] simulation {simulation_id + 1} failed: {exc}")
            if not self.paths:
                self.paths = self._failed_paths()
            self.paths_by_event = self.normalize_paths(self.paths)
            self.max_steps = max(len(p) for p in self.paths_by_event) if self.paths_by_event else 1

        return SimulationRecord(
            simulation_id=simulation_id,
            starts=starts,
            goals=goals,
            paths=paths,
            trial=trial,
            plan_ok=plan_ok,
        )

    # ------------------------------------------------------------
    # Animation
    # ------------------------------------------------------------
    _KEY_LEFT = {81, 2, 2424832, 65361, ord("a")}
    _KEY_RIGHT = {83, 3, 2555904, 65363, ord("d")}
    _KEY_PAGE_UP = {85, 9, 2162688, 65365}
    _KEY_PAGE_DOWN = {86, 8, 2228224, 65366}
    _KEY_HOME = {80, ord("0"), 2359296, 65360}
    _KEY_END = {87, ord("9"), 2293760, 65367}

    @staticmethod
    def _wait_key(delay_ms: int) -> int:
        if hasattr(cv2, "waitKeyEx"):
            return cv2.waitKeyEx(delay_ms) & 0xFFFFFFFF
        return cv2.waitKey(delay_ms) & 0xFF

    def animate(self, grid=None, eval_trials: int = 100):
        """
        Interactive evaluation visualizer.

        1. Select a method with 1/2/3 and set agent count with the Agents slider.
        2. Press s to start 100 simulations (each with random starts/goals).
        3. Scrub events with arrows / Event slider; Space advances to the next simulation.
        """
        if grid is None:
            raise ValueError("Grid environment is required for evaluation.")

        self._sidebar_w = 340
        window = "MAPF Evaluator"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)

        show_w = min(1600, self.canvas_w + self._sidebar_w)
        show_h = min(950, self.canvas_h)
        cv2.resizeWindow(window, show_w, show_h)

        total_sims = max(1, int(eval_trials))
        active_source: Optional[str] = None
        eval_started = False
        eval_complete = False
        sim_index = 0
        step = 0
        planning = False
        current_trial = None
        eval_result = None
        simulations = []
        trackbar_sync = {"lock": False}
        agents_sync = {"lock": False}
        rng = np.random.default_rng()

        def clamp_step(value: int) -> int:
            if self.max_steps <= 0:
                return 0
            return max(0, min(value, self.max_steps - 1))

        def sync_trackbar() -> None:
            trackbar_sync["lock"] = True
            max_val = max(0, self.max_steps - 1)
            cv2.setTrackbarMax("Event", window, max_val)
            cv2.setTrackbarPos("Event", window, clamp_step(step))
            trackbar_sync["lock"] = False

        def show() -> None:
            frame = self.render_ui_frame(
                step, active_source=active_source, sim_index=sim_index,
                total_sims=total_sims, eval_started=eval_started,
                eval_complete=eval_complete, planning=planning,
                eval_result=eval_result, current_trial=current_trial,
            )
            cv2.imshow(window, frame)

        def on_trackbar(value: int) -> None:
            nonlocal step
            if trackbar_sync["lock"]:
                return
            step = clamp_step(value)
            show()

        def on_agents(value: int) -> None:
            if agents_sync["lock"] or eval_started:
                return
            self.total_agents = max(1, min(value, self._max_agents))
            self.agent_colors = self.assign_colors(self.total_agents)
            show()

        cv2.createTrackbar("Event", window, 0, 0, on_trackbar)
        agents_sync["lock"] = True
        cv2.createTrackbar("Agents", window, self.total_agents, self._max_agents, on_agents)
        cv2.setTrackbarMin("Agents", window, 1)
        agents_sync["lock"] = False

        def set_step(value: int) -> None:
            nonlocal step
            step = clamp_step(value)
            sync_trackbar()
            show()

        def load_simulation(index: int) -> None:
            nonlocal sim_index, step, planning, current_trial, eval_result, eval_complete

            if index >= total_sims:
                eval_complete = True
                from visualization.evaluate import aggregate_trials
                trials = [s.trial for s in simulations]
                eval_result = aggregate_trials(trials)
                eval_result.simulations = list(simulations)
                print(f"[visualizer] evaluation complete: {eval_result.summary()}")
                show()
                return

            sim_index = index
            planning = True
            show()
            record = self.run_simulation(
                grid, active_source, sim_index, seed=int(BASE_SEED + sim_index)
            )
            simulations.append(record)
            current_trial = record.trial
            step = 0
            planning = False

            from visualization.evaluate import aggregate_trials
            eval_result = aggregate_trials([s.trial for s in simulations])
            eval_result.simulations = list(simulations)

            sync_trackbar()
            show()

        def start_evaluation() -> None:
            nonlocal eval_started, eval_complete, sim_index, step
            nonlocal current_trial, eval_result, simulations

            if active_source is None:
                print("[visualizer] Select a method with 1/2/3 first.")
                return
            if eval_started and not eval_complete:
                return

            eval_started = True
            eval_complete = False
            sim_index = 0
            step = 0
            current_trial = None
            eval_result = None
            simulations = []
            self.paths = []
            self.paths_by_event = []
            self.starts = []
            self.goals = []
            self.max_steps = 0
            sync_trackbar()
            load_simulation(0)

        def next_simulation() -> None:
            if not eval_started or eval_complete or planning:
                return
            load_simulation(sim_index + 1)

        show()

        while True:
            key = self._wait_key(30)
            if key == -1:
                continue

            if key in (ord("q"), 27):
                break

            if not eval_started:
                if key in (ord("1"), ord("2"), ord("3")):
                    idx = key - ord("1")
                    if idx < len(self._PLANNER_MENU):
                        active_source = self._PLANNER_MENU[idx][0]
                        print(f"[visualizer] selected method: {active_source}")
                elif key == ord("s"):
                    start_evaluation()
                show()
                continue

            if eval_complete:
                show()
                continue

            if key == ord(" "):
                next_simulation()
                continue
            if key in self._KEY_LEFT:
                set_step(step - 1)
                continue
            if key in self._KEY_RIGHT:
                set_step(step + 1)
                continue
            if key in self._KEY_PAGE_UP:
                set_step(step - 5)
                continue
            if key in self._KEY_PAGE_DOWN:
                set_step(step + 5)
                continue
            if key in self._KEY_HOME:
                set_step(0)
                continue
            if key in self._KEY_END:
                set_step(self.max_steps - 1)
                continue

            show()

        cv2.destroyAllWindows()

    def start(self, grid=None, interface: bool = False, eval_trials: int = 100):
        if grid is None:
            raise ValueError("Grid environment is required for evaluation.")

        if interface:
            self.animate(grid=grid, eval_trials=eval_trials)
        else:
            total_sims = max(1, int(eval_trials))
            active_source: Optional[str] = None
            eval_started = False
            eval_complete = False
            sim_index = 0
            current_trial = None
            eval_result = None
            simulations = []
            rng = np.random.default_rng()

            def load_simulation(index: int) -> None:
                nonlocal sim_index, current_trial, eval_result, eval_complete

                if index == total_sims:
                    eval_complete = True
                    from visualization.evaluate import aggregate_trials
                    trials = [s.trial for s in simulations]
                    eval_result = aggregate_trials(trials)
                    eval_result.simulations = list(simulations)
                    print(f"[eval] evaluation complete: {eval_result.summary()}")

                    append_evaluation_result(self.total_agents, eval_result)
                    return

                sim_index = index
                record = self.run_simulation(
                    grid, active_source, sim_index, seed=int(BASE_SEED + sim_index)
                )
                simulations.append(record)
                current_trial = record.trial

                from visualization.evaluate import aggregate_trials
                eval_result = aggregate_trials([s.trial for s in simulations])
                eval_result.simulations = list(simulations)

            def start_evaluation() -> None:
                nonlocal eval_started, eval_complete, sim_index
                nonlocal current_trial, eval_result, simulations

                if active_source is None:
                    print("[visualizer] Select a method with 1/2/3 first.")
                    return
                if eval_started and not eval_complete:
                    return

                eval_started = True
                eval_complete = False
                sim_index = 0
                current_trial = None
                eval_result = None
                simulations = []
                self.paths = []
                self.paths_by_event = []
                self.starts = []
                self.goals = []
                self.max_steps = 0

                print("Start evaluating...")
                while not eval_complete:
                    load_simulation(sim_index)
                    print(f"[eval] summary (simulation {sim_index+1} out of {eval_trials}): {eval_result.summary()}")
                    sim_index += 1

            self.total_agents = int(input("Input number of agents: "))

            idx = int(input("Select method (0: STT-CBS, 1: MAPPO, 2: Dec-MCTS, 3: Dec-MCGS): "))
            active_source = self._PLANNER_MENU[idx][0]
            start_evaluation()

def append_evaluation_result(num_agents, result, filename="evaluation_results.xlsx"):
    from pathlib import Path
    import pandas as pd

    row = pd.DataFrame([{
        "num_agents": num_agents,
        "num_trials": result.num_trials,
        "success_rate": result.success_rate,
        "mean_makespan": result.mean_makespan,
        "mean_soc": result.mean_soc,
        "mean_compute_time": result.mean_compute_time,
        "std_makespan": result.std_makespan,
        "std_soc": result.std_soc,
    }])

    if Path(filename).exists():
        df = pd.read_excel(filename)
        df = pd.concat([df, row], ignore_index=True)
        print("Rows after append:", len(df))
    else:
        df = row
        print("Created new file")

    df.to_excel(filename, index=False)