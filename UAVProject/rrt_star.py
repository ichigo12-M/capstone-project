import numpy as np
import math
import random


class RRTStarNode:

    def __init__(self, x, y):

        self.x = float(x)
        self.y = float(y)

        self.parent = None

        self.cost = 0.0


class RRTStar:

    def __init__(
        self,
        start,
        goal,
        obstacle_points,
        x_bounds=(-2.0, 20.0),
        y_bounds=(-10.0, 10.0),
        max_iterations=1500,
        step_size=1.0,
        search_radius=2.5,
        obstacle_radius=1.0
    ):

        self.start = np.array(
            start,
            dtype=np.float32
        )

        self.goal = np.array(
            goal,
            dtype=np.float32
        )

        self.obstacle_points = np.array(
            obstacle_points,
            dtype=np.float32
        )

        self.x_bounds = x_bounds
        self.y_bounds = y_bounds

        self.max_iterations = max_iterations

        self.step_size = step_size

        self.search_radius = search_radius

        self.obstacle_radius = obstacle_radius

        self.nodes = []

    # =====================================================
    # DISTANCE
    # =====================================================

    def distance(self, p1, p2):

        return float(
            np.linalg.norm(
                np.array(p1) -
                np.array(p2)
            )
        )

    # =====================================================
    # SAMPLE
    # =====================================================

    def sample_random_point(self):

        # Goal bias.
        # Occasionally sample the goal directly.

        if random.random() < 0.15:

            return self.goal.copy()

        x = random.uniform(
            self.x_bounds[0],
            self.x_bounds[1]
        )

        y = random.uniform(
            self.y_bounds[0],
            self.y_bounds[1]
        )

        return np.array(
            [x, y],
            dtype=np.float32
        )

    # =====================================================
    # NEAREST NODE
    # =====================================================

    def nearest_node(self, point):

        distances = [
            self.distance(
                [node.x, node.y],
                point
            )
            for node in self.nodes
        ]

        index = int(
            np.argmin(distances)
        )

        return self.nodes[index]

    # =====================================================
    # STEER
    # =====================================================

    def steer(self, nearest, target):

        nearest_point = np.array(
            [nearest.x, nearest.y],
            dtype=np.float32
        )

        direction = target - nearest_point

        distance = np.linalg.norm(
            direction
        )

        if distance == 0:

            return nearest_point.copy()

        if distance <= self.step_size:

            return target.copy()

        direction = (
            direction / distance
        )

        new_point = (
            nearest_point
            + direction * self.step_size
        )

        return new_point

    # =====================================================
    # COLLISION CHECK
    # =====================================================

    def is_collision_free(
        self,
        point1,
        point2
    ):

        point1 = np.array(
            point1,
            dtype=np.float32
        )

        point2 = np.array(
            point2,
            dtype=np.float32
        )

        segment = point2 - point1

        length = np.linalg.norm(
            segment
        )

        if length == 0:

            return True

        # Sample along the edge.

        number_of_samples = max(
            int(
                math.ceil(
                    length / 0.20
                )
            ),
            2
        )

        for t in np.linspace(
            0.0,
            1.0,
            number_of_samples
        ):

            point = (
                point1
                + t * segment
            )

            # Distance from this path point
            # to every obstacle point.

            distances = np.linalg.norm(
                self.obstacle_points
                - point,
                axis=1
            )

            if np.any(
                distances
                <= self.obstacle_radius
            ):

                return False

        return True

    # =====================================================
    # NEAR NODES
    # =====================================================

    def near_nodes(self, point):

        nearby = []

        for node in self.nodes:

            node_point = np.array(
                [node.x, node.y],
                dtype=np.float32
            )

            if (
                self.distance(
                    node_point,
                    point
                )
                <= self.search_radius
            ):

                nearby.append(node)

        return nearby

    # =====================================================
    # CHOOSE BEST PARENT
    # =====================================================

    def choose_best_parent(
        self,
        new_point,
        nearest
    ):

        best_parent = nearest

        best_cost = (
            nearest.cost
            + self.distance(
                [nearest.x, nearest.y],
                new_point
            )
        )

        nearby_nodes = self.near_nodes(
            new_point
        )

        for node in nearby_nodes:

            node_point = [
                node.x,
                node.y
            ]

            if not self.is_collision_free(
                node_point,
                new_point
            ):

                continue

            new_cost = (
                node.cost
                + self.distance(
                    node_point,
                    new_point
                )
            )

            if new_cost < best_cost:

                best_cost = new_cost

                best_parent = node

        return (
            best_parent,
            best_cost
        )

    # =====================================================
    # REWIRE
    # =====================================================

    def rewire(
        self,
        new_node
    ):

        nearby_nodes = self.near_nodes(
            [new_node.x, new_node.y]
        )

        for node in nearby_nodes:

            if node is new_node:

                continue

            new_cost = (
                new_node.cost
                + self.distance(
                    [new_node.x, new_node.y],
                    [node.x, node.y]
                )
            )

            if new_cost >= node.cost:

                continue

            if not self.is_collision_free(
                [new_node.x, new_node.y],
                [node.x, node.y]
            ):

                continue

            node.parent = new_node

            node.cost = new_cost

    # =====================================================
    # BUILD PATH
    # =====================================================

    def build_path(
        self,
        goal_node
    ):

        path = []

        current = goal_node

        while current is not None:

            path.append(
                [current.x, current.y]
            )

            current = current.parent

        path.reverse()

        return np.array(
            path,
            dtype=np.float32
        )

    # =====================================================
    # PLAN
    # =====================================================

    def plan(self):

        self.nodes = []

        start_node = RRTStarNode(
            self.start[0],
            self.start[1]
        )

        self.nodes.append(
            start_node
        )

        best_goal_node = None

        best_goal_cost = float("inf")

        for iteration in range(
            self.max_iterations
        ):

            random_point = (
                self.sample_random_point()
            )

            nearest = (
                self.nearest_node(
                    random_point
                )
            )

            new_point = self.steer(
                nearest,
                random_point
            )

            # Check bounds.

            if not (
                self.x_bounds[0]
                <= new_point[0]
                <= self.x_bounds[1]
            ):

                continue

            if not (
                self.y_bounds[0]
                <= new_point[1]
                <= self.y_bounds[1]
            ):

                continue

            # Check new edge.

            if not self.is_collision_free(
                [nearest.x, nearest.y],
                new_point
            ):

                continue

            # Choose best parent.

            parent, cost = (
                self.choose_best_parent(
                    new_point,
                    nearest
                )
            )

            new_node = RRTStarNode(
                new_point[0],
                new_point[1]
            )

            new_node.parent = parent

            new_node.cost = cost

            self.nodes.append(
                new_node
            )

            # Rewire.

            self.rewire(
                new_node
            )

            # -------------------------------------------------
            # Try connecting to goal
            # -------------------------------------------------

            goal_distance = (
                self.distance(
                    new_point,
                    self.goal
                )
            )

            if goal_distance <= self.step_size * 1.5:

                if self.is_collision_free(
                    new_point,
                    self.goal
                ):

                    goal_node = RRTStarNode(
                        self.goal[0],
                        self.goal[1]
                    )

                    goal_node.parent = (
                        new_node
                    )

                    goal_node.cost = (
                        new_node.cost
                        + goal_distance
                    )

                    if (
                        goal_node.cost
                        < best_goal_cost
                    ):

                        best_goal_node = (
                            goal_node
                        )

                        best_goal_cost = (
                            goal_node.cost
                        )

        # -----------------------------------------------------
        # No path
        # -----------------------------------------------------

        if best_goal_node is None:

            return None

        # -----------------------------------------------------
        # Return optimized path
        # -----------------------------------------------------

        path = self.build_path(
            best_goal_node
        )

        return path