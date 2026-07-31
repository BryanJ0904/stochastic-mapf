from __future__ import annotations

import time
from copy import copy
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from cost_tracer import CostTracer
from stt_cbs.stastar import state


class MAPFAction():
    """
    Action for a single agent.

    Attributes
    ----------
    player : int
        Current player or agent.
    move : Tuple[int, int]
        Grid movement direction.
    """

    def __init__(self, player, x, y):
        self.player = player
        self.x = x
        self.y = y

    def __str__(self):
        return str((self.x, self.y))

    def __repr__(self):
        return str(self)

    def __eq__(self, other):
        return self.__class__ == other.__class__ and self.x == other.x and self.y == other.y and self.player == other.player

    def __hash__(self):
        return hash((self.x, self.y, self.player))


class MAPFState:
    """
    MCTS-compatible wrapper around the Grid environment.
    Used to store actual information of the environment.
    """

    def __init__(
            self,
            grid: Grid | None = None,
            max_action: int = 100,
    ):
        # ------------------------------------------------------------
        # REQUIRED ENVIRONMENT ATTRIBUTES
        # ------------------------------------------------------------
        self.env = grid

        # Keep ALL important Grid attributes accessible
        self.grid_size = self.env.grid_size
        self.robot_radius = self.env.robot_radius
        self.static_obstacles = self.env.static_obstacles

        self.minx = self.env.minx
        self.maxx = self.env.maxx
        self.miny = self.env.miny
        self.maxy = self.env.maxy

        self.grid = self.env.grid
        self.rows = self.env.rows
        self.cols = self.env.cols

        self.n_v = self.env.n_v
        self.lambda_v = self.env.lambda_v

        # ------------------------------------------------------------
        # AGENT INFORMATION
        # ------------------------------------------------------------
        interface = self.env.interface

        self.starts = getattr(interface, "starts", [])
        agent_positions = [
            np.array(pos, dtype=np.int32)
            for pos in self.starts
        ]

        self.goals = getattr(interface, "goals", [])
        agent_goals = [
            np.array(pos, dtype=np.int32)
            for pos in self.goals
        ]

        self.agent_positions = [np.array(p, dtype=np.int32) for p in agent_positions]
        self.agent_goals = [np.array(g, dtype=np.int32) for g in agent_goals]

        self.num_agents = len(self.agent_positions)
        self.agents = [f"agent_{i}" for i in range(self.num_agents)]
        self.remaining_delay = [0.0 for _ in range(self.num_agents)]
        self.target_positions = list(self.agent_positions)
        self.reached_goal = [False for _ in range(self.num_agents)]
        self.agent_positions_after_action = [
            [list(coord)] for coord in self.starts
        ]

        # ------------------------------------------------------------
        # CHECK IF CURRENT STATE HAS CONFLICT
        # ------------------------------------------------------------
        self.conflict = False

        # ------------------------------------------------------------
        # COST TRACER
        # ------------------------------------------------------------
        self.ct = CostTracer(self.env)
        self.costmap = {}
        for i, goal in enumerate(self.goals):
            dist_map = self.ct.bfs_cost_to_goal(goal)
            self.costmap[i] = self.ct.normalize_invert_costmap(dist_map)
        # ------------------------------------------------------------
        # MCTS STATE VARIABLES
        # ------------------------------------------------------------
        self.action_count = [0 for _ in range(self.num_agents)]
        self.max_action = max_action

    # ============================================================
    # OPTIONAL DEBUGGING
    # ============================================================
    def __repr__(self):
        return (
            f"MAPFState("
            f"step={self.action_count}, "
            f"delays={self.remaining_delay}, "
            f"positions={self.agent_positions}, "
            f"goals={self.agent_goals}, "
            f"agent_positions_after_action={self.agent_positions_after_action}, "
            f"conflict={self.conflict}"
            f")"
        )


class DecMAPFState:
    """
    Decentralized MCTS state wrapper for MAPF.
    Used to store information from the perspective of a single agent.

    - getPossibleActions()
    - takeAction(action)
    - isTerminal()
    - getReward()

    Example
    -------
    initialState = DecMAPFState()

    mcts = mcts(timeLimit=1000)
    action = mcts.search(initialState=initialState)

    print(action)
    """

    def __init__(
            self,
            global_state: MAPFState | None = None,
            player: int = 1
    ):
        # ------------------------------------------------------------
        # GLOBAL ENVIRONMENT ATTRIBUTES
        # ------------------------------------------------------------

        # SELF.ENV ONLY USED FOR DELAY SAMPLE
        self.env = global_state.env

        self.grid_size = global_state.env.grid_size
        self.robot_radius = global_state.env.robot_radius
        self.static_obstacles = {
            tuple(obstacle)
            for obstacle in global_state.env.static_obstacles
        }

        self.minx = global_state.env.minx
        self.maxx = global_state.env.maxx
        self.miny = global_state.env.miny
        self.maxy = global_state.env.maxy

        self.grid = global_state.env.grid
        self.rows = global_state.env.rows
        self.cols = global_state.env.cols

        self.n_v = global_state.env.n_v
        self.lambda_v = global_state.env.lambda_v

        # ------------------------------------------------------------
        # AGENT STATE VARIABLES
        # ------------------------------------------------------------
        self.player = player
        self.num_agents = global_state.num_agents
        self.action_count = global_state.action_count[player]
        self.max_action = global_state.max_action

        # AGENT-SPECIFIC INFORMATION (only for this player)
        self.start = global_state.starts[player]
        self.goal = global_state.goals[player]
        self.agent_position = np.array(global_state.agent_positions[player], dtype=np.int32)
        self.agent_goal = np.array(self.goal, dtype=np.int32)
        self.agent_position_before_action = np.array(global_state.agent_positions[player], dtype=np.int32)
        self.agent_name = f"agent_{player}"
        self.remaining_delay = global_state.remaining_delay[player]
        self.target_position = global_state.target_positions[player]
        self.reached_goal = global_state.reached_goal[player]
        self.obs_agents = self._get_observable_agents(global_state)
        # self.obs_agents = {}
        # if self.obs_agent_positions is not None:
        #     for agent_id, obs in self.obs_agent_positions.items():
        #         self.obs_agents[agent_id] = {
        #             "position": np.array(obs["position"], dtype=np.int32),
        #             "target_position": np.array(obs["target_position"], dtype=np.int32),
        #             "goal": np.array(obs["goal"], dtype=np.int32),
        #             "remaining_delay": float(obs["remaining_delay"]),
        #         }

        # CHECK IF CURRENT STATE HAS CONFLICT
        self.conflict = False

        # COST TRACER
        self.ct = global_state.ct
        self.costmap = global_state.costmap
        # dist_map = self.ct.bfs_cost_to_goal(tuple(self.goal))
        # self.costmap = self.ct.normalize_invert_costmap(dist_map)

    # ============================================================
    # ACTION SPACE
    # ============================================================
    def getPossibleActions(self, position: np.ndarray | None = None, player: int | None = None):
        """
        Generate valid actions for the current player.

        Returns
        -------
        List[MAPFAction]
        """

        actions = []

        current_pos = self.agent_position if position is None else position
        current_player = self.player if player is None else player

        # Stay, Up, Down, Left, Right
        directions = [
            (0, 0),
            (0, 1),
            (0, -1),
            (-1, 0),
            (1, 0),
        ]

        for dx, dy in directions:
            next_pos = np.array(
                [
                    current_pos[0] + dx * self.grid_size,
                    current_pos[1] + dy * self.grid_size,
                ],
                dtype=np.int32,
            )

            valid = self._is_valid_position(next_pos)
            if self._is_valid_position(next_pos):
                actions.append(
                    MAPFAction(
                        player=current_player,
                        x=dx,
                        y=dy
                    )
                )

        return actions

    # ============================================================
    # TRANSITION FUNCTION
    # ============================================================
    def takeAction(self, action: MAPFAction):
        """
        Apply action for the controlled agent.
        """

        new_state = copy(self)
        new_state.agent_position = self.agent_position.copy()
        new_state.agent_position_before_action = self.agent_position.copy()
        new_state.remaining_delay = self.remaining_delay
        new_state.target_position = self.target_position
        new_state.reached_goal = self.reached_goal
        new_state.conflict = self.conflict
        new_state.obs_agents = {
            agent_id: {
                "position": obs["position"].copy(),
                "target_position": obs["target_position"].copy(),
                "goal": obs["goal"],
                "remaining_delay": obs["remaining_delay"],
            }
            for agent_id, obs in self.obs_agents.items()
        }

        # ---- ASSIGN TARGET FOR THIS AGENT ----
        if new_state.remaining_delay <= 0:
            new_state.delayed = False
            current = new_state.agent_position
            target = np.array(
                [
                    current[0] + action.x * new_state.grid_size,
                    current[1] + action.y * new_state.grid_size,
                ],
                dtype=np.int32,
            )

            new_state.target_position = target
            # new_state.agent_positions_after_action.append(list(tuple(target)))

            delay = new_state.env.sample_vertex_delay(current)
            new_state.remaining_delay = delay
        else:
            new_state.delayed = True

        while new_state.isTerminal() == False:
            # ---- ASSIGN TARGETS FOR OBSERVABLE AGENTS ----
            if new_state.obs_agents:
                for agent_id, obs in new_state.obs_agents.items():
                    if obs["remaining_delay"] <= 0:
                        current = obs["position"]
                        possible_actions = new_state.getPossibleActions(position=current, player=agent_id)
                        # picked_action = possible_actions[np.random.randint(len(possible_actions))]
                        picked_action = self.selectBestAction(possible_actions, agent_id, obs)
                        target = np.array(
                            [
                                current[0] + picked_action.x * new_state.grid_size,
                                current[1] + picked_action.y * new_state.grid_size,
                            ],
                            dtype=np.int32,
                        )
                        obs["target_position"] = target
                        obs["remaining_delay"] = new_state.env.sample_vertex_delay(current)
                        # print(f"Agent {agent_id} picks action {picked_action} with delay {obs['remaining_delay']}")

            # ---- ADVANCE TIME ----
            delay_entries = [
                ("player", new_state.remaining_delay)
            ]
            if new_state.obs_agents:
                delay_entries.extend(
                    (agent_id, obs["remaining_delay"])
                    for agent_id, obs in new_state.obs_agents.items()
                )

            dt = min(delay for _, delay in delay_entries) if delay_entries else 0.0
            if dt > 0:
                new_state.remaining_delay = max(0.0, new_state.remaining_delay - dt)
                for obs in new_state.obs_agents.values():
                    obs["remaining_delay"] = max(0.0, obs["remaining_delay"] - dt)

            # ---- DETERMINE WHICH AGENT MOVES ----
            ready_agents = []
            if new_state.remaining_delay <= 0:
                ready_agents.append("player")
            if new_state.obs_agents:
                for agent_id, obs in new_state.obs_agents.items():
                    if obs["remaining_delay"] <= 0:
                        ready_agents.append(agent_id)

            mover = None
            if "player" in ready_agents:
                mover = "player"
            elif ready_agents:
                mover = min(ready_agents)

            # ---- APPLY MOVEMENT FOR THE READY AGENT ----
            if mover == "player":
                if not new_state._free_conflicts(new_state.target_position, new_state.obs_agents):
                    new_state.conflict = True
                new_state.agent_position = new_state.target_position
                new_state.action_count += 1
            elif mover is not None:
                obs = new_state.obs_agents[mover]
                obs_target = obs["target_position"]
                # print(f"Agent {mover} moves from {obs['position']} to {obs_target} with delay {obs['remaining_delay']}")
                if np.array_equal(obs_target, new_state.agent_position):
                    new_state.conflict = True
                else:
                    for other_id, other_obs in new_state.obs_agents.items():
                        if other_id == mover:
                            continue
                        if np.array_equal(obs_target, other_obs["position"]):
                            collision = True
                            break
                    obs["position"] = obs_target.copy()
            # if new_state.obs_agents:
            #     new_state.obs_agents = {
            #         agent_id: {
            #             "position": obs["position"].copy(),
            #             "target_position": obs["target_position"].copy(),
            #             "goal": obs["goal"].copy(),
            #             "remaining_delay": obs["remaining_delay"],
            #         }
            #         for agent_id, obs in new_state.obs_agents.items()
            #     }
            # ---- CHECK IF PLAYER IS READY ----
            # Exit loop when player's delay is 0
            if new_state.remaining_delay <= 0:
                break
        return new_state

    # ============================================================
    # TERMINAL CHECK
    # ============================================================
    def isTerminal(self):
        """
        Terminal if:
        - agent reached goal
        - conflict happened
        - exceeded max steps
        """

        if np.array_equal(self.agent_position, self.agent_goal):
            return True

        if self.conflict:
            return True

        if self.action_count >= self.max_action:
            return True

        return False

    # ============================================================
    # REWARD FUNCTION
    # ============================================================
    def getValueEstimate(self):

        """
        Get value estimate for current agent position.
        """
        local_costmap_obs = self.ct.get_local_costmap_obs(
            self.costmap[self.player],
            pos=self.start,
            target=tuple(self.agent_position)
        )
        return local_costmap_obs[1]

    def getReward(self):
        """
        Reward definition:

        +10.0 -> agent reached goal from a non-goal position
         0.0 -> agent remained at goal
        -5.0 -> conflict detected
         0.5 -> moved toward the goal according to cost tracer
        -0.5 -> moved away from the goal according to cost tracer
        -0.3 -> no movement
        """

        # ============================================================
        # SUCCESS CONDITION
        # ============================================================
        prev_position = self.agent_position_before_action

        # if self.delayed or self.remaining_delay > 0:
        #     return 0.0
        # elif self.remaining_delay == 0:
        if np.array_equal(self.agent_position, self.agent_goal):
            return 1.0
        # elif self.conflict:
        #     return -1.0
        # elif not np.array_equal(self.agent_position, prev_position):
        else:
            local_costmap_obs = self.ct.get_local_costmap_obs(
                self.costmap[self.player],
                pos=tuple(prev_position),
                target=tuple(self.agent_position)
            )
            return local_costmap_obs[1]
        # else:
        #     return 0.0

    # ============================================================
    # HELPER FUNCTIONS
    # ============================================================
    def selectBestAction(self, possible_actions, agent_id, obs):
        """
        Pick the action that moves toward the best (lowest-cost / highest-value)
        cell on the inverted cost map, instead of choosing randomly.
        """
        if not possible_actions:
            return None  # no legal moves — caller should handle this case

        # Build the cost map for this agent's goal
        current = obs["position"]
        costmap = self.costmap[agent_id]

        best_action = None
        best_score = float("-inf")  # since normalize_invert => higher is better

        for action in possible_actions:
            next_pos = np.array([current[0] + action.x, current[1] + action.y])

            local_costmap_obs = self.ct.get_local_costmap_obs(
                costmap,
                pos=tuple(current),
                target=tuple(next_pos)
            )
            score = 2 * local_costmap_obs[1] - 1

            if score > best_score:
                best_score = score
                best_action = action

        return best_action

    def _is_valid_position(self, position: np.ndarray) -> bool:
        """
        Check whether position is:
        - inside boundary
        - not colliding with static obstacle
        """

        x, y = position

        # Boundary check
        if x < self.minx or x > self.maxx:
            return False

        if y < self.miny or y > self.maxy:
            return False

        # Static obstacle collision
        return (int(x), int(y)) not in self.static_obstacles

    def _free_conflicts(self, player_target, obs_agents):
        """
        Detect conflicts between the player agent and observable agents.

        Parameters
        ----------
        player_target : np.ndarray
            Proposed next position for the player agent.

        obs_agents : dict
            Observable agents with position and target information.

        Returns
        -------
        bool
            True if no conflict exists.
            False if the player collides with any observable agent.
        """
        if not self._is_valid_position(player_target):
            return False

        if obs_agents is None:
            return True

        for obs in obs_agents.values():
            if np.array_equal(player_target, obs["position"]):
                return False
        return True

    def _get_observable_agents(self, global_state):
        """
        Detect all observable agent positions.

        Parameters
        ----------
        global_state : MAPFState
            Global state containing all agent positions.

        Returns
        -------
        dict or None
            Dictionary with agent_id as key and position info as value.
            Returns None if no other agents exist.
        """
        observable = {}

        for agent_id in range(global_state.num_agents):
            if agent_id == self.player:
                continue

            observable[agent_id] = {
                "position": global_state.agent_positions[agent_id].copy(),
                "target_position": np.array(
                    global_state.target_positions[agent_id],
                    dtype=np.int32,
                ),
                "goal": global_state.agent_goals[agent_id].copy(),
                "remaining_delay": float(
                    global_state.remaining_delay[agent_id]
                ),
            }

        return observable if observable else None

    # ============================================================
    # OPTIONAL DEBUGGING
    # ============================================================
    def __repr__(self):
        return (
            f"DecMAPFState("
            f"player={self.player}, "
            f"delay={self.remaining_delay}, "
            f"position={self.agent_position}, "
            f"target={self.target_position}, "
            f"goal={self.agent_goal}, "
            f"conflict={self.conflict}, "
            f"observable agents={self.obs_agents}"
            f")"
        )


# class DecMAPFState:
#     """
#     Decentralized MCTS state wrapper for MAPF — OFFLINE variant.
#
#     Used to store information from the perspective of a single agent being
#     planned, where every *other* agent considered here is either:
#       (a) already fully planned, with a fixed path + an expected arrival
#           time at each waypoint of that path, or
#       (b) not yet planned, and therefore invisible / non-constraining.
#
#     There is no shared "live" global_state position for other agents during
#     planning -- that concept only exists at execution time. So instead of
#     reading global_state.agent_positions[other_agent], this class reads each
#     fixed agent's path and predicts, via the travel-time *distribution* (not
#     a sample), an occupancy window for each cell in that path:
#
#         [expected_arrival - margin, expected_arrival + margin]
#
#     Conflicts are checked against that window rather than a single point.
#
#     - getPossibleActions()
#     - takeAction(action)
#     - isTerminal()
#     - getReward()
#
#     Example
#     -------
#     initialState = DecMAPFState(global_state=global_state, player=0,
#                                  fixed_agents=fixed_agents)
#
#     mcts = mcts(timeLimit=1000)
#     action = mcts.search(initialState=initialState)
#
#     print(action)
#     """
#
#     def __init__(
#         self,
#         global_state: MAPFState | None = None,
#         player: int = 1,
#         fixed_agents: dict | None = None,
#         t_estimate: float = 0.0,
#         occupancy_margin: float = 0.0,
#     ):
#         # ------------------------------------------------------------
#         # GLOBAL ENVIRONMENT ATTRIBUTES
#         # ------------------------------------------------------------
#         self.env = global_state.env
#
#         self.grid_size = global_state.env.grid_size
#         self.robot_radius = global_state.env.robot_radius
#         self.static_obstacles = global_state.env.static_obstacles
#
#         self.minx = global_state.env.minx
#         self.maxx = global_state.env.maxx
#         self.miny = global_state.env.miny
#         self.maxy = global_state.env.maxy
#
#         self.grid = global_state.env.grid
#         self.rows = global_state.env.rows
#         self.cols = global_state.env.cols
#
#         self.n_v = global_state.env.n_v
#         self.lambda_v = global_state.env.lambda_v
#
#         # ------------------------------------------------------------
#         # AGENT STATE VARIABLES
#         # ------------------------------------------------------------
#         self.player = player
#         self.num_agents = global_state.num_agents
#
#         # AGENT-SPECIFIC INFORMATION (only for this player)
#         self.start = global_state.starts[player]
#         self.goal = global_state.goals[player]
#         self.agent_position = np.array(global_state.agent_positions[player], dtype=np.int32)
#         self.agent_goal = np.array(self.goal, dtype=np.int32)
#         self.agent_name = f"agent_{player}"
#         self.agent_positions_after_action = [list(self.agent_position)]
#
#         # ------------------------------------------------------------
#         # TIME BOOKKEEPING (replaces remaining_delay's role as a clock)
#         # ------------------------------------------------------------
#         # t_estimate is "expected elapsed time since this agent's plan
#         # started," advanced deterministically using expected_vertex_delay.
#         # It exists purely so we can look up, in a fixed agent's path,
#         # roughly which waypoint they're expected to occupy at this time --
#         # there is no real shared clock across agents anymore.
#         self.t_estimate = t_estimate
#         self.occupancy_margin = occupancy_margin
#
#         # ------------------------------------------------------------
#         # FIXED (ALREADY-PLANNED) AGENTS -- replaces live obs_agents
#         # ------------------------------------------------------------
#         # fixed_agents: {agent_id: {"path": [...], "arrival_times": [...]}}
#         # path[i] is the position at expected time arrival_times[i].
#         # Only agents already planned appear here; not-yet-planned agents
#         # are simply absent (no ground truth about them exists yet).
#         self.fixed_agents = fixed_agents or {}
#         self.reached_goal = np.array_equal(self.agent_position, self.agent_goal)
#
#         # obs_agents now means "fixed agents whose path passes near my
#         # current position around my current expected time" -- computed
#         # fresh each step instead of carried over and mutated in place.
#         self.obs_agents = self._get_observable_fixed_agents()
#
#         # CHECK IF CURRENT STATE HAS CONFLICT
#         self.conflict = False
#
#         # COST TRACER (only for this player's goal)
#         self.ct = global_state.ct
#         dist_map = self.ct.bfs_cost_to_goal(tuple(self.goal))
#         self.costmap = self.ct.normalize_invert_costmap(dist_map)
#
#     # ============================================================
#     # ACTION SPACE
#     # ============================================================
#     def getPossibleActions(self, position: np.ndarray | None = None, player: int | None = None):
#         """
#         Generate valid actions for the current player.
#
#         Returns
#         -------
#         List[MAPFAction]
#         """
#
#         actions = []
#
#         current_pos = self.agent_position if position is None else position
#         current_player = self.player if player is None else player
#
#         # Stay, Up, Down, Left, Right
#         directions = [
#             (0, 0),
#             (0, 1),
#             (0, -1),
#             (-1, 0),
#             (1, 0),
#         ]
#
#         for dx, dy in directions:
#             next_pos = np.array(
#                 [
#                     current_pos[0] + dx * self.grid_size,
#                     current_pos[1] + dy * self.grid_size,
#                 ],
#                 dtype=np.int32,
#             )
#
#             if self._is_valid_position(next_pos):
#                 actions.append(
#                     MAPFAction(
#                         player=current_player,
#                         x=dx,
#                         y=dy
#                     )
#                 )
#
#         return actions
#
#     # ============================================================
#     # TRANSITION FUNCTION
#     # ============================================================
#     def takeAction(self, action: MAPFAction):
#         """
#         Apply action for the controlled agent.
#
#         Unlike the online version, this never samples a real delay and never
#         guesses what a fixed agent does -- a fixed agent's future is already
#         fully determined by its committed path. Time advances by the
#         *expected* vertex delay (a deterministic value from the travel-time
#         model), used only to index into fixed agents' arrival-time tables.
#         """
#
#         new_state = deepcopy(self)
#
#         if new_state.conflict:
#             return new_state
#
#         current = new_state.agent_position
#         target = np.array(
#             [
#                 current[0] + action.x * new_state.grid_size,
#                 current[1] + action.y * new_state.grid_size,
#             ],
#             dtype=np.int32,
#         )
#
#         # Expected (deterministic) duration of this move, from the model's
#         # mean -- NOT a Monte Carlo sample of one realized outcome. Offline
#         # planning must not let one random draw decide the search tree.
#         expected_dt = new_state.env.expected_vertex_delay(current)
#         new_state.t_estimate = new_state.t_estimate + expected_dt
#
#         # ---- CONFLICT CHECK against fixed agents' occupancy windows ----
#         if not new_state._free_conflicts(target, new_state.t_estimate):
#             new_state.conflict = True
#
#         new_state.agent_position = target
#         new_state.agent_positions_after_action.append(list(target))
#         new_state.reached_goal = np.array_equal(new_state.agent_position, new_state.agent_goal)
#
#         # Recompute which fixed agents are relevant from the new position /
#         # new expected time. Fixed agents themselves never change here --
#         # their paths are already committed -- only which of them we're
#         # currently checking against changes.
#         new_state.obs_agents = new_state._get_observable_fixed_agents()
#
#         return new_state
#
#     # ============================================================
#     # TERMINAL CHECK
#     # ============================================================
#     def isTerminal(self):
#         """
#         Terminal if:
#         - agent reached goal
#         - conflict already detected (no point continuing this rollout branch)
#         """
#
#         if np.array_equal(self.agent_position, self.agent_goal):
#             return True
#
#         if self.conflict:
#             return True
#
#         return False
#
#     # ============================================================
#     # REWARD FUNCTION
#     # ============================================================
#     def getValueEstimate(self):
#         """
#         Get value estimate for current agent position.
#         """
#         local_costmap_obs = self.ct.get_local_costmap_obs(
#             self.costmap,
#             pos=self.start,
#             target=tuple(self.agent_position)
#         )
#         return local_costmap_obs[1]
#
#     def getReward(self):
#         """
#         Reward definition:
#
#         +10.0 -> agent reached goal from a non-goal position
#          0.0 -> agent remained at goal
#         -5.0 -> conflict (predicted overlap with a fixed agent's occupancy window)
#          0.5 -> moved toward the goal according to cost tracer
#         -0.5 -> moved away from the goal according to cost tracer
#         -0.3 -> no movement
#         """
#
#         prev_position = (
#             np.array(self.agent_positions_after_action[-2], dtype=np.int32)
#             if len(self.agent_positions_after_action) >= 2
#             else np.array(self.start, dtype=np.int32)
#         )
#
#         if np.array_equal(self.agent_position, self.agent_goal):
#             if not np.array_equal(prev_position, self.agent_goal):
#                 return 10.0
#             return 0.0
#         elif self.conflict:
#             return -5.0
#         elif not np.array_equal(self.agent_position, prev_position):
#             local_costmap_obs = self.ct.get_local_costmap_obs(
#                 self.costmap,
#                 pos=tuple(prev_position),
#                 target=tuple(self.agent_position)
#             )
#             if local_costmap_obs[0] < local_costmap_obs[1]:
#                 return 0.5
#             return -0.5
#         else:
#             return -0.3
#
#     # ============================================================
#     # HELPER FUNCTIONS
#     # ============================================================
#     def _is_valid_position(self, position: np.ndarray) -> bool:
#         """
#         Check whether position is:
#         - inside boundary
#         - not colliding with static obstacle
#         """
#
#         x, y = position
#
#         if x < self.minx or x > self.maxx:
#             return False
#
#         if y < self.miny or y > self.maxy:
#             return False
#
#         for obstacle in self.static_obstacles:
#             if np.array_equal(position, obstacle):
#                 return False
#
#         return True
#
#     def _free_conflicts(self, player_target, t_estimate) -> bool:
#         """
#         Detect conflicts between the player agent's proposed next position
#         (at expected time t_estimate) and every fixed agent's occupancy
#         window for that same cell.
#
#         Parameters
#         ----------
#         player_target : np.ndarray
#             Proposed next position for the player agent.
#
#         t_estimate : float
#             Expected time the player agent would occupy player_target.
#
#         Returns
#         -------
#         bool
#             True if no conflict exists.
#             False if player_target falls within any fixed agent's
#             occupancy window for that cell.
#         """
#         if not self._is_valid_position(player_target):
#             return False
#
#         if not self.fixed_agents:
#             return True
#
#         for agent_id, info in self.fixed_agents.items():
#             path = info["path"]
#             arrival_times = info["arrival_times"]
#             for cell, t_arr in zip(path, arrival_times):
#                 if np.array_equal(player_target, np.array(cell, dtype=np.int32)):
#                     if abs(t_estimate - t_arr) <= self.occupancy_margin:
#                         return False
#         return True
#
#     def _get_observable_fixed_agents(self):
#         """
#         Find fixed agents whose path comes near (8-neighborhood) the current
#         position within a relevant time window around t_estimate. This
#         replaces the old live 1-cell observation of real agent positions --
#         offline, "observable" means "relevant to check against right now,"
#         not "physically nearby in real time," since fixed agents' true
#         execution-time position is not known either, only their plan.
#
#         Returns
#         -------
#         dict
#             Subset of self.fixed_agents relevant to the current
#             position/time window. Empty dict if none are relevant.
#         """
#         if not self.fixed_agents:
#             return {}
#
#         current_pos = self.agent_position
#
#         neighbors = [
#             (0, 0),
#             (-self.grid_size, -self.grid_size),
#             (-self.grid_size, 0),
#             (-self.grid_size, self.grid_size),
#             (0, -self.grid_size),
#             (0, self.grid_size),
#             (self.grid_size, -self.grid_size),
#             (self.grid_size, 0),
#             (self.grid_size, self.grid_size),
#         ]
#         neighbor_cells = {
#             (current_pos[0] + dx, current_pos[1] + dy) for dx, dy in neighbors
#         }
#
#         relevant = {}
#         for agent_id, info in self.fixed_agents.items():
#             path = info["path"]
#             arrival_times = info["arrival_times"]
#             for cell, t_arr in zip(path, arrival_times):
#                 if tuple(cell) in neighbor_cells and abs(t_arr - self.t_estimate) <= max(
#                     self.occupancy_margin, self.env.expected_vertex_delay(current_pos)
#                 ):
#                     relevant[agent_id] = info
#                     break
#
#         return relevant
#
#     # ============================================================
#     # OPTIONAL DEBUGGING
#     # ============================================================
#     def __repr__(self):
#         return (
#             f"DecMAPFState("
#             f"player={self.player}, "
#             f"t_estimate={self.t_estimate}, "
#             f"position={self.agent_position}, "
#             f"goal={self.agent_goal}, "
#             f"conflict={self.conflict}, "
#             f"fixed agents nearby={list(self.obs_agents.keys())}"
#             f")"
#         )

# ================================================================
# EXAMPLE USAGE
# ================================================================
if __name__ == "__main__":
    from mcts import mcts
    from stt_mapf.grid import Grid

    grid = Grid(r"C:\Users\Lenovo\Documents\PyCharm\mapf\stt_mapf\scenario1.yaml")
    grid.interface.starts = [(0, 1), (12, 10)]
    grid.interface.goals = [(6, 5), (15, 8)]
    total_agents = len(grid.interface.starts)
    agent_paths = [
        [tuple(start)]
        for start in grid.interface.starts
    ]

    global_state = MAPFState(grid=grid)
    agent_states = {}

    for curr_agent in range(total_agents):
        agent_states[curr_agent] = DecMAPFState(global_state=global_state, player=curr_agent)
    print(global_state)
    print(agent_states)

    paths = {agent_id: [tuple(state.agent_position)] for agent_id, state in agent_states.items()}
    planner = mcts(iterationLimit=1000)

    # Run MCTS search for each agent
    for curr_agent in range(total_agents):
        action = planner.search(initialState=agent_states[curr_agent])

        if action is not None:
            # Calculate target position
            current_pos = agent_states[curr_agent].agent_position
            target_pos = np.array([
                current_pos[0] + action.x * agent_states[curr_agent].grid_size,
                current_pos[1] + action.y * agent_states[curr_agent].grid_size
            ], dtype=np.int32)

            # Update global state
            global_state.target_positions[curr_agent] = target_pos
            global_state.remaining_delay[curr_agent] = global_state.env.sample_vertex_delay(current_pos)
            global_state.agent_positions_after_action[curr_agent].append(list(tuple(target_pos)))
            global_state.action_count[curr_agent] += 1

            # Check if agent reached goal
            if np.array_equal(current_pos, global_state.agent_goals[curr_agent]):
                global_state.reached_goal[curr_agent] = True

            # Update path
            paths[curr_agent].append(tuple(target_pos))

    # print("Global state after initial MCTS search:")
    # print(f"  Agent positions: {global_state.agent_positions}")
    # print(f"  Target positions: {global_state.target_positions}")
    # print(f"  Remaining delays: {global_state.remaining_delay}")
    # print(f"  Reached goals: {global_state.reached_goal}")
    # print(f"  Action counts: {global_state.action_count}\n")

    # ================================================================
    # MAIN LOOP: Continuous planning and execution
    # ================================================================
    iteration = 0
    while not all(global_state.reached_goal) and not all(
            global_state.action_count[i] >= global_state.max_action
            for i in range(total_agents)
    ):
        iteration += 1
        # print(f"\n{'='*60}")
        # print(f"Iteration {iteration}")
        # print(f"{'='*60}")

        # ---- ADVANCE TIME TO NEXT EVENT ----
        all_delays = [global_state.remaining_delay[i] for i in range(total_agents)
                      if not global_state.reached_goal[i]]
        dt = min(all_delays) if all_delays else 0.0

        if dt > 0:
            for i in range(total_agents):
                if not global_state.reached_goal[i]:
                    global_state.remaining_delay[i] = max(0.0, global_state.remaining_delay[i] - dt)

        # ---- FIND READY AGENTS ----
        ready_agents = [i for i in range(total_agents)
                        if global_state.remaining_delay[i] <= 0 and
                        global_state.action_count[i] < global_state.max_action and
                        not global_state.reached_goal[i]]

        # print(f"Time advanced: {dt}")
        # print(f"Ready agents: {ready_agents}")

        # ---- UPDATE AGENT POSITIONS FOR READY AGENTS ----
        for agent_id in ready_agents:
            global_state.agent_positions[agent_id] = global_state.target_positions[agent_id].copy()
            # print(f"  Agent {agent_id} moved to position {tuple(global_state.agent_positions[agent_id])}")

        # ---- RUN PLANNER FOR EACH READY AGENT ----
        for curr_agent in ready_agents:
            # Rebuild state from latest global_state so observations reflect
            # any earlier ready-agent decisions in this event
            current_agent_state = DecMAPFState(global_state=global_state, player=curr_agent)

            # Check if agent reached goal
            current_pos = current_agent_state.agent_position
            if np.array_equal(current_pos, current_agent_state.agent_goal):
                global_state.reached_goal[curr_agent] = True
                # print(f"  Agent {curr_agent} reached goal!")
                continue

            # print(f"\n  Planning for agent {curr_agent}...")
            action = planner.search(initialState=current_agent_state)
            # print(f"  Action: {action}")

            if action is not None:
                # Calculate target position
                current_pos = current_agent_state.agent_position
                target_pos = np.array([
                    current_pos[0] + action.x * current_agent_state.grid_size,
                    current_pos[1] + action.y * current_agent_state.grid_size
                ], dtype=np.int32)

                # Update global state
                global_state.target_positions[curr_agent] = target_pos
                global_state.remaining_delay[curr_agent] = global_state.env.sample_vertex_delay(current_pos)
                global_state.agent_positions_after_action[curr_agent].append(list(tuple(target_pos)))
                global_state.action_count[curr_agent] += 1

                # Update path
                paths[curr_agent].append(tuple(target_pos))

        print(global_state)
        # print(f"\nGlobal state after iteration {iteration}:")
        # print(f"  Agent positions: {global_state.agent_positions}")
        # print(f"  Target positions: {global_state.target_positions}")
        # print(f"  Remaining delays: {global_state.remaining_delay}")
        # print(f"  Reached goals: {global_state.reached_goal}")
        # print(f"  Action counts: {global_state.action_count}")

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print("Paths after MCTS planning:")
    for agent_id, path in paths.items():
        print(f"  Agent {agent_id}: {path}")
    print(f"\nFinal state:")
    print(f"  Reached goals: {global_state.reached_goal}")
    print(f"  Action counts: {global_state.action_count}")