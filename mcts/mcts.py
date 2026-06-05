from __future__ import division

import time
import math
import random
import numpy as np

def randomPolicy(state):
    while not state.isTerminal():
        try:
            action = random.choice(state.getPossibleActions())
        except IndexError:
            raise Exception("Non-terminal state has no possible actions: " + str(state))
        state = state.takeAction(action)
    return state.getReward()

def selectBestAction(state, actions):
    best_action = None
    best_score = -float("inf")

    for action in actions:
        next_state = state.takeAction(action)
        score = next_state.getReward()

        # print(f"Action: {action}\n New state: {next_state}\n Reward: {score}")
        if score > best_score:
            best_score = score
            best_action = action
    # print(best_action)
    return best_action

def guidedPolicy(state):
    total_reward = 0.0
    discount = 1.0
    epsilon = 0.2
    gamma = 0.96
    max_depth = 3
    depth = 0
    while depth < max_depth:
        # print(depth)
        actions = state.getPossibleActions()

        if not actions:
            break

        try:
            if random.random() < epsilon:
                action = random.choice(actions)
            else:
                action = selectBestAction(state, actions)
        except IndexError:
            raise Exception("Non-terminal state has no possible actions: " + str(state))

        next_state = state.takeAction(action)
        reward = next_state.getReward()
        total_reward += discount * reward
        discount *= gamma

        state = next_state
        depth += 1

        # if depth == 1:
        #     print(f"First Action: {action}\n New state: {next_state}\n Reward: {reward}")
        # elif depth == 99:
        #     print(f"Last Action: {action}\n New state: {next_state}\n Reward: {reward}")
        # print(f"Best Action: {action}\n New state: {next_state}\n Reward: {reward}")

    # bootstrap value estimate
    total_reward += discount * state.getValueEstimate()

    return total_reward


class treeNode():
    def __init__(self, state, parent):
        self.state = state
        self.isTerminal = state.isTerminal()
        self.isFullyExpanded = self.isTerminal
        self.parent = parent
        self.numVisits = 0
        self.totalReward = 0
        self.action = None
        self.children = {}


class mcts():
    def __init__(self, timeLimit=None, iterationLimit=None, explorationConstant=1 / math.sqrt(2),
                 rolloutPolicy=guidedPolicy):
        if timeLimit != None:
            if iterationLimit != None:
                raise ValueError("Cannot have both a time limit and an iteration limit")
            # time taken for each MCTS search in milliseconds
            self.timeLimit = timeLimit
            self.limitType = 'time'
        else:
            if iterationLimit == None:
                raise ValueError("Must have either a time limit or an iteration limit")
            # number of iterations of the search
            if iterationLimit < 1:
                raise ValueError("Iteration limit must be greater than one")
            self.searchLimit = iterationLimit
            self.limitType = 'iterations'
        self.explorationConstant = explorationConstant
        self.rollout = rolloutPolicy

    def search(self, initialState):
        self.root = treeNode(initialState, None)

        if self.limitType == 'time':
            timeLimit = time.time() + self.timeLimit / 1000
            while time.time() < timeLimit:
                self.executeRound()
        else:
            for i in range(self.searchLimit):
                self.executeRound()

        # self.printTree(max_depth=10)

        # print(self.root.children.items())
        bestChild = self.getBestChild(self.root, 0)
        return self.getAction(self.root, bestChild)

    def executeRound(self):
        node = self.selectNode(self.root)
        reward = self.rollout(node.state)
        # print(f"{node.state} {reward}")
        self.backpropogate(node, reward)

    def selectNode(self, node):
        while not node.isTerminal:
            if node.isFullyExpanded:
                node = self.getBestChild(node, self.explorationConstant)
            else:
                return self.expand(node)
        return node

    def expand(self, node):
        actions = node.state.getPossibleActions()
        for action in actions:
            if action not in node.children.keys():
                newNode = treeNode(node.state.takeAction(action), node)
                newNode.action = action
                node.children[action] = newNode
                if len(actions) == len(node.children):
                    node.isFullyExpanded = True
                return newNode

        raise Exception("Should never reach here")

    def printTree(self, node=None, depth=0, max_depth=5):

        if node is None:
            node = self.root

        if depth > max_depth:
            return

        indent = "  " * depth

        if node.parent is None:
            action_str = "ROOT"
        else:
            action_str = str(node.action)

        visits = node.numVisits

        if visits > 0:
            avg_reward = node.totalReward / visits
        else:
            avg_reward = 0.0

        print(
            f"{indent}"
            f"Depth={depth} | "
            f"Action={action_str} | "
            f"Visits={visits} | "
            f"AvgReward={avg_reward:.3f} | "
            f"State={node.state}"
            f"Children={len(node.children)}"
        )

        for child in node.children.values():
            self.printTree(child, depth + 1, max_depth)

    def backpropogate(self, node, reward):
        while node is not None:
            node.numVisits += 1
            node.totalReward += reward
            node = node.parent

    def getBestChild(self, node, explorationValue):
        bestValue = float("-inf")
        bestNodes = []
        for child in node.children.values():
            nodeValue = child.totalReward / child.numVisits + explorationValue * math.sqrt(
                2 * math.log(node.numVisits) / child.numVisits)
            if nodeValue > bestValue:
                bestValue = nodeValue
                bestNodes = [child]
            elif nodeValue == bestValue:
                bestNodes.append(child)
        return random.choice(bestNodes)

    def getAction(self, root, bestChild):
        for action, node in root.children.items():
            if node is bestChild:
                return action
