# agent.py
import random
from collections import deque


class SimpleReflexAgent:
    """A memoryless agent that reacts only to the current percept."""

    def sense_and_act(self, percept: dict) -> str:
        if percept['food_here']:
            return 'suck'
        if percept['wall_ahead']:
            return 'turn_left'
        return 'move_forward'


class ModelBasedAgent:
    """A reflex agent with a small internal model of visited cells and facing direction."""

    _LEFT_TURN = {
        (0, 1): (-1, 0),
        (-1, 0): (0, -1),
        (0, -1): (1, 0),
        (1, 0): (0, 1),
    }
    _RIGHT_TURN = {value: key for key, value in _LEFT_TURN.items()}

    def __init__(self):
        self.visited_cells = set()
        self.last_action = None
        self.current_pos_estimate = (0, 0)
        self.facing_direction = (0, 1)

    def _cell_to_left(self, pos):
        x, y = pos
        dx, dy = self._LEFT_TURN[self.facing_direction]
        return x + dx, y + dy

    def _advance(self, pos):
        x, y = pos
        dx, dy = self.facing_direction
        return x + dx, y + dy

    def sense_and_act(self, percept: dict) -> str:
        self.visited_cells.add(self.current_pos_estimate)

        if percept['food_here']:
            action = 'suck'
        elif percept['wall_ahead']:
            left_cell = self._cell_to_left(self.current_pos_estimate)
            if self.last_action == 'turn_left' or left_cell in self.visited_cells:
                action = 'turn_right'
            else:
                action = 'turn_left'
        else:
            action = 'move_forward'
            self.current_pos_estimate = self._advance(self.current_pos_estimate)

        if action == 'turn_left':
            self.facing_direction = self._LEFT_TURN[self.facing_direction]
        elif action == 'turn_right':
            self.facing_direction = self._RIGHT_TURN[self.facing_direction]

        self.last_action = action
        return action


class GreedyGridAgent(SimpleReflexAgent):
    """Compatibility agent used by the simulator."""


class SearchAgent:
    """A simple breadth-first search agent for static grid paths."""

    def bfs_search(self, start_pos, goal_pos, walls, grid_size):
        width, height = grid_size
        wall_set = set(walls)
        queue = deque([(start_pos, [])])
        visited = {start_pos}

        directions = [
            ((0, 1), 'Up'),
            ((1, 0), 'Right'),
            ((0, -1), 'Down'),
            ((-1, 0), 'Left'),
        ]

        while queue:
            position, path = queue.popleft()
            if position == goal_pos:
                return path

            for (dx, dy), action in directions:
                next_pos = (position[0] + dx, position[1] + dy)
                if not (0 <= next_pos[0] < width and 0 <= next_pos[1] < height):
                    continue
                if next_pos in wall_set or next_pos in visited:
                    continue
                visited.add(next_pos)
                queue.append((next_pos, path + [action]))

        return None