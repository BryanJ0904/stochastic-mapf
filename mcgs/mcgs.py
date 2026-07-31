from __future__ import division

import math
import random
import time
import numpy as np

# Tuned parameters
ROLLOUT_SIMULATIONS = 1
ROLLOUT_GAMMA = 0.9
ROLLOUT_MAX_DEPTH = 3
ROLLOUT_EPSILON = 0.1
ROLLOUT_CONFLICT_RATE_CONFIDENCE = 2

def is_wait_action(action):
    """Check if action is a wait/no-op (no movement)."""
    if hasattr(action, 'x') and hasattr(action, 'y'):
        return action.x == 0 and action.y == 0
    elif isinstance(action, tuple) and len(action) == 2:
        return action == (0, 0)
    return False

def getActions(state, actions):
    """
    Score and rank actions, separate into best and alternatives.
    Returns (best_actions, alternative_actions) where best has highest reward.
    """
    scored = []

    # If already at goal, prefer wait action
    if np.array_equal(state.agent_position, state.agent_goal):
        best_actions = []
        non_best_actions = []
        for action in actions:
            if is_wait_action(action):
                best_actions.append(action)
            else:
                non_best_actions.append(action)
        return best_actions, non_best_actions

    # Score all actions
    for action in actions:
        next_state = state.takeAction(action)
        reward = next_state.getReward()
        scored.append((reward, action))

    # Sort by reward descending
    scored.sort(key=lambda x: x[0], reverse=True)

    best_score = scored[0][0]
    best_actions = [action for score, action in scored if score == best_score]
    non_best_actions = [action for score, action in scored if score != best_score]

    return best_actions, non_best_actions

def guidedPolicy(node):
    rewards = []
    if np.array_equal(node.state.agent_position, node.state.agent_goal):
        return None

    for _ in range(ROLLOUT_SIMULATIONS):

        sim_state = node.state

        total_reward = 0.0
        discount = 1.0
        depth = 0

        while depth < ROLLOUT_MAX_DEPTH:
            actions = sim_state.getPossibleActions()

            if not actions:
                break

            try:
                best_actions, alt_actions = getActions(
                    sim_state,
                    actions
                )
            except IndexError:
                raise Exception(
                    "Non-terminal state has no possible actions: "
                    + str(sim_state)
                )

            # --------------------------------------------------
            # Exploration increases with depth
            # --------------------------------------------------
            epsilon = (
                0.0
                + (ROLLOUT_EPSILON - 0.0)
                * (depth / ROLLOUT_MAX_DEPTH)
            )

            if random.random() < epsilon and alt_actions:
                # pick among non-best actions
                action = random.choice(alt_actions)
            else:
                # always pick best action near root
                action = random.choice(best_actions)

            next_state = sim_state.takeAction(action)

            reward = next_state.getReward()

            total_reward += discount * reward
            discount *= ROLLOUT_GAMMA

            sim_state = next_state

            # print(depth, sim_state.agent_position, reward)
            depth += 1

        if sim_state.conflict:
            node.numConflicts += 1
        node.numRollout += 1
        rewards.append((math.exp(total_reward / ROLLOUT_MAX_DEPTH) - 1) / (math.e - 1))

    return np.mean(rewards)

# def guidedPolicy(state):
#     NUM_SIMULATIONS = 3
#     rewards = []
#
#     if np.array_equal(state.agent_position, state.agent_goal):
#         return None
#
#     for _ in range(NUM_SIMULATIONS):
#         sim_state = state
#         total_reward = 0.0
#         discount = 1.0
#         gamma = 0.98
#         max_depth = 5
#         depth = 0
#
#         #start = time.perf_counter()
#         while depth < max_depth and not sim_state.conflict:
#             actions = sim_state.getPossibleActions()
#
#             if not actions:
#                 break
#
#             try:
#                 best_actions = selectBestAction(sim_state, actions)
#                 # print(best_actions)
#             except IndexError:
#                 raise Exception(
#                     "Non-terminal state has no possible actions: "
#                     + str(sim_state)
#                 )
#
#             action = np.random.choice(best_actions)
#             next_state = sim_state.takeAction(action)
#             # random.shuffle(best_actions)
#             # for a in best_actions:
#             #     ns = sim_state.takeAction(a)
#             #     if not ns.conflict:
#             #         next_state = ns
#             #         break
#             #
#             # if next_state is None:
#             #     next_state = sim_state.takeAction(random.choice(actions))
#
#             reward = next_state.getReward()
#             total_reward += discount * reward
#             discount *= gamma
#
#             sim_state = next_state
#             depth += 1
#
#         #end = time.perf_counter()
#         #print(f"Simulation time: {end - start:.6f} seconds")
#         # if not sim_state.conflict:
#         #     total_reward += discount * sim_state.getValueEstimate()
#
#         rewards.append(total_reward)
#
#     return np.mean(rewards)

def _to_hashable(x):
    """Recursively convert numpy arrays / lists / dicts into hashable tuples."""
    if isinstance(x, np.ndarray):
        return tuple(x.tolist())
    if isinstance(x, (list, tuple)):
        return tuple(_to_hashable(v) for v in x)
    if isinstance(x, dict):
        # sort by key so ordering never matters
        return tuple(
            (k, _to_hashable(v)) for k, v in sorted(x.items(), key=lambda kv: kv[0])
        )
    return x


def state_key(state):
    """
    Canonical hashable key for a DecMAPFState, used to decide whether two
    states are "similar" and should be merged into the same graph node.

    Per the spec: same player, position, target, goal, conflict, and
    observable_agents (WITHOUT each agent's remaining_delay).
    delay (this agent's own delay) is also excluded.

    Adjust the attribute names below if your real DecMAPFState differs.
    """
    obs = state.obs_agents
    obs_key = tuple(
        (
            agent_id,
            _to_hashable(info["position"]),
            _to_hashable(info["target_position"]),
            _to_hashable(info["goal"]),
            # remaining_delay deliberately excluded
        )
        for agent_id, info in sorted(obs.items(), key=lambda kv: kv[0])
    )

    return (
        state.player,
        _to_hashable(state.agent_position),
        _to_hashable(state.target_position),
        _to_hashable(state.goal),
        state.conflict,
        obs_key,
    )


class GraphNode:
    def __init__(self, state):
        self.state = state
        self.isTerminal = state.isTerminal()
        self.isFullyExpanded = self.isTerminal
        self.numVisits = 0
        self.numConflicts = 0
        self.numRollout = 0
        self.totalReward = 0.0
        self.children = {}      # action -> GraphNode
        self.parents = set()    # set of GraphNode (multiple parents allowed)

class mcgs():
    """
    Monte Carlo Graph Search: same algorithm shape as your mcts, but
    structurally-similar states (per state_key) are merged into a single
    GraphNode, so the search space is a DAG instead of a tree.

    Key differences from the tree version, and why:

    - Nodes are stored in self.graph: {state_key -> GraphNode}, so expand()
      can look up "have I seen this state before?" instead of always
      allocating a new node.
    - Backprop no longer walks node.parent (a node can have many parents).
      Instead, each call to executeRound() builds an explicit `path` list
      of nodes visited this iteration (root -> ... -> leaf) and backprops
      along *that path only*. This avoids double counting and is the
      standard fix used in Monte Carlo Graph Search (e.g. Czech et al.).
    - depth is no longer stored on the node (a merged node can be reached
      at different depths via different paths), so it's tracked locally
      during the current traversal (`path_depth`) and used only for this
      round's exploration-bonus scaling, mirroring your original formula.
    - Cycle guard: if expanding/selecting would revisit a node already in
      the current path (state recurrence), that child is treated as
      terminal-for-this-rollout to avoid infinite loops.
    """

    def __init__(self, timeLimit=None, iterationLimit=None, explorationConstant=0.1,
                 rolloutPolicy=guidedPolicy):
        if rolloutPolicy is None:
            raise ValueError("rolloutPolicy must be provided (e.g. guidedPolicy)")

        if timeLimit is not None:
            if iterationLimit is not None:
                raise ValueError("Cannot have both a time limit and an iteration limit")
            self.timeLimit = timeLimit
            self.limitType = 'time'
        else:
            if iterationLimit is None:
                raise ValueError("Must have either a time limit or an iteration limit")
            if iterationLimit < 1:
                raise ValueError("Iteration limit must be greater than one")
            self.searchLimit = iterationLimit
            self.limitType = 'iterations'

        self.explorationConstant = explorationConstant
        self.rollout = rolloutPolicy
        self.found_goal = False

        # state_key -> GraphNode. Lets expand() merge similar states.
        self.graph = {}
        self.max_depth = 0

    def search(self, initialState):
        self.graph = {}
        self.max_depth = 0
        self.found_goal = False

        self.root = GraphNode(initialState)
        self.graph[state_key(initialState)] = self.root

        if self.limitType == 'time':
            timeLimit = time.time() + self.timeLimit / 1000
            while time.time() < timeLimit:
                result = self.executeRound()
                if result is not None:
                    return result
        else:
            for _ in range(self.searchLimit):
                result = self.executeRound()
                if result is not None:
                    return result

        return []

    def executeRound(self):
        node, path = self.selectNode(self.root)

        # reward = self.rollout(node.state_with_mean_delay() if hasattr(node, "state_with_mean_delay") else node.state)
        reward = self.rollout(node)

        # print(f"Player {node.state.player} state: {node.state.agent_position} {node.state.agent_goal}: Reward: {reward}\n State: {node.state}\n")

        if reward is None:
            self.backpropogate(path, 10.0)
            self.found_goal = True
            return self.getBestPath(path)
        else:
            self.backpropogate(path, reward)

    def selectNode(self, root):
        """
        Walk down the graph from root, returning (leaf_node, path) where
        path is the list of nodes visited this iteration, root included.
        Used instead of node.parent during backprop since nodes can have
        multiple parents.
        """
        node = root
        path = [node]
        depth = 0
        visited_keys = {state_key(node.state)}

        while not node.isTerminal:
            if node.isFullyExpanded:
                child = self.getBestChild(node, depth, self.explorationConstant)
                if child is None:
                    break
                child_key = state_key(child.state)
                if child_key in visited_keys:
                    # cycle: this state already appears earlier in this
                    # iteration's path. Stop here rather than looping.
                    break
                node = child
                path.append(node)
                visited_keys.add(child_key)
                depth += 1
            else:
                # start = time.perf_counter()
                expanded = self.expand(node, depth)
                # end = time.perf_counter()
                path.append(expanded)
                return expanded, path

        return node, path

    def expand(self, node, depth):
        actions = node.state.getPossibleActions()
        for action in actions:
            if action not in node.children:
                child_state = node.state.takeAction(action)
                key = state_key(child_state)

                existing = self.graph.get(key)
                if existing is not None:
                    # Merge: reuse the existing graph node instead of
                    # creating a new one. Average the delay in.
                    # existing.merge_delay(child_state.remaining_delay)
                    # print(f"MERGED: state {child_state.agent_position} already exists with {existing.numVisits} visits")
                    existing.parents.add(node)
                    node.children[action] = existing
                    newNode = existing
                    # print(f"Merged node {newNode.state} at depth {depth}")
                else:
                    newNode = GraphNode(child_state)
                    newNode.parents.add(node)
                    node.children[action] = newNode
                    self.graph[key] = newNode
                    # print(f"Expanded node {newNode.state} at depth {depth}")

                self.max_depth = max(self.max_depth, depth + 1)
                if len(actions) == len(node.children):
                    node.isFullyExpanded = True
                return newNode

        raise Exception("Should never reach here")

    def backpropogate(self, path, reward):
        for node in path:
            node.numVisits += 1
            node.totalReward += reward

    def getBestChild(self, node, depth, explorationConstant):
        bestValue = float("-inf")
        bestNodes = []
        conflictRate = node.numConflicts / (max(node.numRollout, 1.0) + ROLLOUT_CONFLICT_RATE_CONFIDENCE)
        denom = self.max_depth if self.max_depth > 0 else 1
        riskFactor = 1.0 - 0.5 * conflictRate
        for child in node.children.values():
            if child.numVisits == 0:
                bestNodes = [child]
                bestValue = float("inf")
                continue
            explorationValue = explorationConstant * ((depth+1) / (denom+1)) ** (2 + np.log2(denom+1))
            nodeValue = child.totalReward / child.numVisits + explorationValue * riskFactor * math.sqrt(math.log(max(node.numVisits, 1)) / child.numVisits)
            if nodeValue > bestValue:
                bestValue = nodeValue
                bestNodes = [child]
            elif nodeValue == bestValue:
                bestNodes.append(child)
        if not bestNodes:
            return None
        return random.choice(bestNodes)

    def getAction(self, root, bestChild):
        for action, node in root.children.items():
            if node is bestChild:
                return action

    # def getBestPath(self, root):
    #     path_actions = []
    #     node = root
    #     visited = {id(node)}
    #
    #     while node.children:
    #         # Pick child with highest total reward accumulated
    #         best_child = max(
    #             node.children.values(),
    #             key=lambda c: c.totalReward if c.numVisits > 0 else float('-inf'),
    #             default=None
    #         )
    #
    #         if best_child is None or id(best_child) in visited:
    #             break
    #
    #         action = self.getAction(node, best_child)
    #         path_actions.append(action)
    #         node = best_child
    #         visited.add(id(node))
    #
    #     return path_actions

    def getBestPath(self, path):
        """Convert a path of GraphNodes to a sequence of actions."""
        actions = []

        for i in range(len(path) - 1):
            parent = path[i]
            child = path[i + 1]

            # Find which action from parent leads to child
            for action, child_node in parent.children.items():
                if child_node is child:
                    actions.append(action)
                    break

        return actions

    # def getBestPath(self, root):
    #     path_actions = []
    #     node = root
    #     visited = {id(node)}
    #
    #     while node.children:
    #         best_child = self.getBestChild(node, 0, 0)
    #         # print(f"{best_child.state}, Reward: {best_child.totalReward / best_child.numVisits if best_child.numVisits else 0.0}")
    #         if best_child is None or id(best_child) in visited:
    #             # cycle or dead end in the merged graph: stop extracting
    #             break
    #         action = self.getAction(node, best_child)
    #         path_actions.append(action)
    #         node = best_child
    #         visited.add(id(node))
    #     return path_actions


    def printAllNodes(self, max_nodes=200):
        """
        Flat dump of every unique (merged) node in the search, regardless
        of position in the graph. Call as search.printAllNodes() — takes
        no node argument, since it walks self.graph directly.
        """
        count = 0
        for key, node in self.graph.items():
            if count >= max_nodes:
                print(f"... ({len(self.graph) - count} more nodes)")
                break
            avg_reward = node.totalReward / node.numVisits if node.numVisits else 0.0
            print(
                f"Visits={node.numVisits} | AvgReward={avg_reward:.3f} | "
                f"Parents={len(node.parents)} | Children={len(node.children)} | State={node.state}"
                # f"MeanDelay={node.mean_delay:.4f} | State={node.state}"
            )
            count += 1

    def printGraph(self, node=None, depth=0, max_depth=100, _visited=None):
        """
        Tree-style print starting from `node` (defaults to self.root),
        walking node.children the way the original MCTS printTree did.
        Safe to call as search.printGraph(self.root) or just
        search.printGraph() — both work, unlike before.

        Since this is now a graph, the same node can appear under more
        than one parent; _visited guards against re-descending into a
        node already printed earlier in this call (which would otherwise
        loop forever if a child points back at an ancestor, or just
        produce a confusingly huge dump if a popular merged node is
        reachable from many branches).
        """
        if node is None:
            node = self.root
        if _visited is None:
            _visited = set()

        if depth > max_depth:
            return

        indent = "  " * depth
        visits = node.numVisits
        conflicts = node.numConflicts
        rollout = node.numRollout
        avg_reward = node.totalReward / visits if visits else 0.0

        already_seen = id(node) in _visited
        marker = " [merged, already shown above]" if already_seen else ""

        print(
            f"{indent}Depth={depth} | Visits={visits} | Conflicts={conflicts} | Rollout={rollout} | AvgReward={avg_reward:.3f} | "
            f"Parents={len(node.parents)} | Children={len(node.children)} | State={node.state}{marker}"
            # f"MeanDelay={node.mean_delay:.4f} | State={node.state}{marker}"
        )

        if already_seen:
            return
        _visited.add(id(node))

        for child in node.children.values():
            self.printGraph(child, depth + 1, max_depth, _visited)