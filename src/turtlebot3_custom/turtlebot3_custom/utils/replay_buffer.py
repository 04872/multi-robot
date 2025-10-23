import numpy as np
import torch
from collections import defaultdict

class ReplayBuffer:
    def __init__(self, capacity, num_robots, obs_dim, action_dim):
        self.capacity = capacity
        self.num_robots = num_robots
        self.position = 0
        self.full = False
        
        # 初始化缓冲区
        self.buffer = {
            'laser_scans': [],
            'goal_positions': [],
            'velocities': [],
            'actions': [],
            'rewards': [],
            'values': [],
            'dones': [],
            'log_probs': []  # 添加log_probs存储
        }
        
    def add(self, obs, action, reward, value, done, log_prob=None):
        # 分解观测
        laser_scan = obs[0]
        goal_position = obs[1]
        velocity = obs[2]
        
        # 存储经验
        experience = {
            'laser_scans': laser_scan,
            'goal_positions': goal_position,
            'velocities': velocity,
            'actions': action,
            'rewards': reward,
            'values': value,
            'dones': done,
            'log_probs': log_prob if log_prob is not None else 0.0  # 默认值
        }
        
        # 添加到缓冲区
        for key, value in experience.items():
            if len(self.buffer[key]) < self.capacity:
                self.buffer[key].append(value)
            else:
                self.buffer[key][self.position] = value
                
        self.position = (self.position + 1) % self.capacity
        if self.position == 0:
            self.full = True
            
    def sample(self):
        print("一次 sample")
        if not self.full:
            size = self.position
        else:
            size = self.capacity
            
        # 转换为numpy数组
        batch = {}
        for key in self.buffer.keys():
            batch[key] = np.array(self.buffer[key][:size])
            
        return batch
        
    def clear(self):
        for key in self.buffer.keys():
            self.buffer[key] = []
        self.position = 0
        self.full = False