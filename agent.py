# agent.py
import random
from collections import deque
import heapq


class SimpleReflexAgent:
    """A memoryless agent that reacts only to the current percept."""
    
    def sense_and_act(self, percept: dict) -> str:
        """Return visual grid actions: 'Up', 'Down', 'Left', 'Right'."""
        if percept.get('food_here', False):
            return 'Stay'
        
        if percept.get('wall_ahead', False):
            return 'Left'
        
        return 'Up'


class ModelBasedAgent:
    """A reflex agent with a small internal model of visited cells and facing direction."""

    def __init__(self):
        self.visited_cells = set()
        self.last_action = None
        self.current_pos_estimate = (0, 0)
        self.facing_direction = (0, 1)
        self.action_history = []
        self.turn_count = 0
    
    def sense_and_act(self, percept: dict) -> str:
        self.visited_cells.add(self.current_pos_estimate)
        
        if percept.get('food_here', False):
            action = 'Stay'
        elif percept.get('wall_ahead', False):
            self.turn_count += 1
            if self.turn_count >= 2:
                self.turn_count = 0
                action = 'Right'
            else:
                action = 'Left'
        else:
            self.turn_count = 0
            if self.facing_direction == (0, 1):
                self.current_pos_estimate = (self.current_pos_estimate[0], self.current_pos_estimate[1] + 1)
            elif self.facing_direction == (0, -1):
                self.current_pos_estimate = (self.current_pos_estimate[0], self.current_pos_estimate[1] - 1)
            elif self.facing_direction == (-1, 0):
                self.current_pos_estimate = (self.current_pos_estimate[0] - 1, self.current_pos_estimate[1])
            elif self.facing_direction == (1, 0):
                self.current_pos_estimate = (self.current_pos_estimate[0] + 1, self.current_pos_estimate[1])
            
            action = self._get_action_from_direction(self.facing_direction)
        
        self._update_facing_direction(action)
        self.last_action = action
        self.action_history.append(action)
        if len(self.action_history) > 5:
            self.action_history.pop(0)
            
        return action
    
    def _update_facing_direction(self, action):
        if action == 'Left':
            left_turn = {
                (0, 1): (-1, 0),
                (-1, 0): (0, -1),
                (0, -1): (1, 0),
                (1, 0): (0, 1)
            }
            self.facing_direction = left_turn[self.facing_direction]
        elif action == 'Right':
            right_turn = {
                (0, 1): (1, 0),
                (1, 0): (0, -1),
                (0, -1): (-1, 0),
                (-1, 0): (0, 1)
            }
            self.facing_direction = right_turn[self.facing_direction]
    
    def _get_action_from_direction(self, direction):
        dir_to_action = {
            (0, 1): 'Up',
            (0, -1): 'Down',
            (-1, 0): 'Left',
            (1, 0): 'Right'
        }
        return dir_to_action.get(direction, 'Up')


class GreedyGridAgent(SimpleReflexAgent):
    """Compatibility agent used by the simulator."""


class SearchAgent:
    """
    A goal-based agent that uses BFS, DFS, or UCS to plan paths to food.
    """
    
    def __init__(self, active_algo='BFS'):
        """
        Initialize the search agent.
        
        Args:
            active_algo: 'BFS', 'DFS', or 'UCS'
        """
        self.plan = []  # Step 1.3: Empty plan list
        self.active_algo = active_algo  # Step 1.3: Config string
        self.grid_size = None
        self.walls = None
        self.all_food = None
    
    def sense_and_act(self, percept: dict) -> str:
        """
        Step 1.3: Generate a plan if none exists, then execute the next action.
        """
        # Update world model from percept
        self.grid_size = percept.get('grid_size', (10, 10))
        self.walls = set(percept.get('walls', []))
        self.all_food = percept.get('all_food', [])
        agent_pos = tuple(percept.get('agent_pos', [0, 0]))
        
        # If plan is empty, generate a new plan (Step 1.3)
        if not self.plan:
            # If no food left, stay in place
            if not self.all_food:
                return 'Stay'
            
            # Find closest food by Manhattan distance
            closest_food = None
            min_distance = float('inf')
            for food in self.all_food:
                food_tuple = tuple(food)
                distance = abs(agent_pos[0] - food_tuple[0]) + abs(agent_pos[1] - food_tuple[1])
                if distance < min_distance:
                    min_distance = distance
                    closest_food = food_tuple
            
            if closest_food is None:
                return 'Stay'
            
            # Generate plan using selected algorithm (Step 1.2)
            if self.active_algo == 'BFS':
                self.plan = self.bfs_search(agent_pos, closest_food, self.walls, self.grid_size)
            elif self.active_algo == 'DFS':
                self.plan = self.dfs_search(agent_pos, closest_food, self.walls, self.grid_size)
            elif self.active_algo == 'UCS':
                self.plan = self.ucs_search(agent_pos, closest_food, self.walls, self.grid_size)
            else:
                self.plan = self.bfs_search(agent_pos, closest_food, self.walls, self.grid_size)
            
            # If no path found, stay in place
            if not self.plan:
                return 'Stay'
        
        # Return the next action from the plan (Step 1.3)
        return self.plan.pop(0)
    
    # ============================================================
    # Step 1.2: BFS Implementation
    # ============================================================
    def bfs_search(self, start_pos, goal_pos, walls, grid_size):
        """
        Breadth-First Search - uses FIFO queue (deque.popleft()).
        Returns a list of actions (strings) from start to goal.
        """
        width, height = grid_size
        wall_set = set(walls)
        
        # FIFO queue stores (position, path)
        queue = deque([(start_pos, [])])
        visited = {start_pos}  # Reached set (Graph Search)
        
        directions = [
            ((0, 1), 'Up'),
            ((0, -1), 'Down'),
            ((-1, 0), 'Left'),
            ((1, 0), 'Right')
        ]
        
        while queue:
            position, path = queue.popleft()  # FIFO
            
            if position == goal_pos:
                return path
            
            for (dx, dy), action in directions:
                next_pos = (position[0] + dx, position[1] + dy)
                
                # Check bounds
                if not (0 <= next_pos[0] < width and 0 <= next_pos[1] < height):
                    continue
                
                # Check walls and visited
                if next_pos in wall_set or next_pos in visited:
                    continue
                
                visited.add(next_pos)
                queue.append((next_pos, path + [action]))
        
        return None  # No path found
    
    # ============================================================
    # Step 1.2: DFS Implementation
    # ============================================================
    def dfs_search(self, start_pos, goal_pos, walls, grid_size):
        """
        Depth-First Search - uses LIFO stack (list.pop()).
        Returns a list of actions (strings) from start to goal.
        """
        width, height = grid_size
        wall_set = set(walls)
        
        # LIFO stack stores (position, path)
        stack = [(start_pos, [])]
        visited = {start_pos}  # Reached set (Graph Search)
        
        directions = [
            ((0, 1), 'Up'),
            ((0, -1), 'Down'),
            ((-1, 0), 'Left'),
            ((1, 0), 'Right')
        ]
        
        while stack:
            position, path = stack.pop()  # LIFO
            
            if position == goal_pos:
                return path
            
            for (dx, dy), action in directions:
                next_pos = (position[0] + dx, position[1] + dy)
                
                # Check bounds
                if not (0 <= next_pos[0] < width and 0 <= next_pos[1] < height):
                    continue
                
                # Check walls and visited
                if next_pos in wall_set or next_pos in visited:
                    continue
                
                visited.add(next_pos)
                stack.append((next_pos, path + [action]))
        
        return None  # No path found
    
    # ============================================================
    # Step 1.2: UCS Implementation
    # ============================================================
    def ucs_search(self, start_pos, goal_pos, walls, grid_size):
        """
        Uniform-Cost Search - uses priority queue (heapq.heappop()).
        Ordered by total path cost g(n).
        Returns a list of actions (strings) from start to goal.
        """
        width, height = grid_size
        wall_set = set(walls)
        
        # Priority queue stores (cost, position, path)
        # All moves cost 1 in this grid
        pq = [(0, start_pos, [])]
        visited = {start_pos: 0}  # position -> cost (reached set)
        
        directions = [
            ((0, 1), 'Up'),
            ((0, -1), 'Down'),
            ((-1, 0), 'Left'),
            ((1, 0), 'Right')
        ]
        
        while pq:
            cost, position, path = heapq.heappop(pq)  # Priority queue
            
            if position == goal_pos:
                return path
            
            for (dx, dy), action in directions:
                next_pos = (position[0] + dx, position[1] + dy)
                new_cost = cost + 1  # Each move costs 1
                
                # Check bounds
                if not (0 <= next_pos[0] < width and 0 <= next_pos[1] < height):
                    continue
                
                # Check walls
                if next_pos in wall_set:
                    continue
                
                # Only visit if we found a better (shorter) path
                if next_pos in visited and visited[next_pos] <= new_cost:
                    continue
                
                visited[next_pos] = new_cost
                heapq.heappush(pq, (new_cost, next_pos, path + [action]))
        
        return None  # No path found


class SearchAgentBFS(SearchAgent):
    """Convenience class for BFS-only search agent."""
    def __init__(self):
        super().__init__(active_algo='BFS')


class SearchAgentDFS(SearchAgent):
    """Convenience class for DFS-only search agent."""
    def __init__(self):
        super().__init__(active_algo='DFS')


class SearchAgentUCS(SearchAgent):
    """Convenience class for UCS-only search agent."""
    def __init__(self):
        super().__init__(active_algo='UCS')