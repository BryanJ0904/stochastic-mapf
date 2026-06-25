from collections import deque
import numpy as np

class CostTracer:
    def __init__(self, env):
        self.env = env

        # Copy boundary information from Grid
        self.minx = env.minx
        self.maxx = env.maxx
        self.miny = env.miny
        self.maxy = env.maxy

        # Convert numpy obstacle array into a set of tuples
        self.static_obstacles = {
            (int(o[0]), int(o[1]))
            for o in env.static_obstacles
        }

    def bfs_cost_to_goal(self, goal):
        """
        BFS shortest-path distance map using:
            self.minx
            self.maxx
            self.miny
            self.maxy

        Assumes:
            self.static_obstacles = set of (x, y)

        Returns:
            dict[(x, y)] = shortest distance to goal
        """

        # distance dictionary
        dist = {}

        # initialize all cells as inf
        for x in range(self.minx, self.maxx + 1):
            for y in range(self.miny, self.maxy + 1):
                dist[(x, y)] = np.inf

        gx, gy = goal

        # goal invalid
        if (gx, gy) in self.static_obstacles:
            return dist

        q = deque()
        q.append((gx, gy))

        dist[(gx, gy)] = 0

        directions = [
            (-1, 0),  # up
            (1, 0),   # down
            (0, -1),  # left
            (0, 1)    # right
        ]

        while q:
            x, y = q.popleft()

            current_dist = dist[(x, y)]

            for dx, dy in directions:
                nx = x + dx
                ny = y + dy

                # boundary check
                if nx < self.minx or nx > self.maxx:
                    continue

                if ny < self.miny or ny > self.maxy:
                    continue

                # obstacle check
                if (nx, ny) in self.static_obstacles:
                    continue

                # already visited
                if dist[(nx, ny)] != np.inf:
                    continue

                dist[(nx, ny)] = current_dist + 1

                q.append((nx, ny))

        return dist

    def normalize_invert_costmap(self, dist_map):
        """
        Converts BFS distances into:
            1 = closest to goal
            0 = far
           -1 = obstacle/unreachable
        """

        valid_distances = [
            d for d in dist_map.values()
            if np.isfinite(d)
        ]

        if len(valid_distances) == 0:
            return {}

        max_dist = max(valid_distances)

        result = {}

        for pos, d in dist_map.items():

            if not np.isfinite(d):
                result[pos] = -1.0

            else:
                normalized = d / max_dist
                inverted = 1.0 - normalized

                result[pos] = inverted

        return result

    def get_local_costmap_obs(self, costmap, pos, target):
        """
        Returns:
            np.array([
                current_position_cost,
                target_position_cost
            ], dtype=np.float32)

        pos:
            current agent position (x, y)

        target:
            target position after movement (x, y)
        """

        ax, ay = pos
        tx, ty = target

        # current position cost
        current_cost = costmap.get((ax, ay), -1.0)

        # target position cost
        if (
                tx < self.minx or tx > self.maxx or
                ty < self.miny or ty > self.maxy
        ):
            target_cost = -1.0

        else:
            target_cost = costmap.get((tx, ty), -1.0)

        return np.array(
            [current_cost, target_cost],
            dtype=np.float32
        )

if __name__ == "__main__":
    ct = CostTracer()
    distmap = ct.bfs_cost_to_goal(goal=(10, 7))
    costmap = ct.normalize_invert_costmap(distmap)
    local_costmap_obs = ct.get_local_costmap_obs(
        costmap,
        pos=(10, 6),
        target=(10, 5)
    )

    print(distmap)
    print(costmap)
    print(local_costmap_obs)
