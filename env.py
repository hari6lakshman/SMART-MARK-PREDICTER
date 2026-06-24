import gymnasium as gym
from gymnasium import spaces
import numpy as np

class StudentEnv(gym.Env):
    def __init__(self):
        super(StudentEnv, self).__init__()
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0]), high=np.array([6.0, 100.0]), dtype=np.float32
        )
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = np.array([2.0, 60.0], dtype=np.float32)
        return self.state, {}

    def step(self, action):
        hours, marks = self.state
        
        if action == 0:
            hours = max(0.0, hours - 0.5)
            marks = max(0.0, marks - np.random.uniform(1, 3))
        elif action == 2:
            hours = min(6.0, hours + 0.5)
            marks = min(100.0, marks + np.random.uniform(2, 5))
        else:
            marks = max(0.0, min(100.0, marks + np.random.uniform(-1, 1)))
            
        reward = marks / 10.0
        if marks > 85.0 and hours < 2.5:
            reward += 2.0
        if hours >= 5.5: 
            reward -= 1.5

        self.state = np.array([hours, marks], dtype=np.float32)
        return self.state, reward, False, False, {}