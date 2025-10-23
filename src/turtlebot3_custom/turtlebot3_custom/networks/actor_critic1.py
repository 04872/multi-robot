#!/usr/bin/env python3
# 不采用
import torch
from .lidar_processor import LidarFeatureExtractor, MultiRobotCoordinator
import torch.nn as nn
import torch.nn.functional as F

class ActorNetwork(nn.Module):
    """Actor网络 - 策略网络"""
    
    def __init__(self, num_robots=4, lidar_dim=360, target_info_dim=3):
        super(ActorNetwork, self).__init__()
        
        self.num_robots = num_robots
        
        # 激光雷达特征提取
        self.lidar_extractor = LidarFeatureExtractor(input_dim=lidar_dim, output_dim=64)
        
        # 多机器人协调
        self.coordinator = MultiRobotCoordinator(
            num_robots=num_robots, 
            lidar_feature_dim=64,
            target_info_dim=target_info_dim
        )
        
        # 动作缩放参数
        self.action_scale_linear = nn.Parameter(torch.tensor(0.2))
        self.action_scale_angular = nn.Parameter(torch.tensor(1.0))
    
    def forward(self, lidar_data, target_info):
        """
        lidar_data: [batch_size, num_robots, 360]
        target_info: [batch_size, num_robots, 3]  # [dx, dy, distance]
        """
        # 提取激光雷达特征
        lidar_features = self.lidar_extractor(lidar_data)
        
        # 生成动作
        actions = self.coordinator(lidar_features, target_info)
        
        # 应用tanh激活并缩放
        actions = torch.tanh(actions)
        actions = actions * torch.stack([
            self.action_scale_linear, 
            self.action_scale_angular
        ], dim=0).unsqueeze(0).unsqueeze(0)
        
        return actions
    
    def get_action_with_log_prob(self, lidar_data, target_info):
        """获取动作和对数概率（用于PPO）"""
        actions = self.forward(lidar_data, target_info)
        
        # 假设动作服从截断正态分布
        log_std = torch.zeros_like(actions) - 1.0  # 小的标准差
        std = torch.exp(log_std)
        
        # 计算对数概率（简化版）
        log_probs = -0.5 * torch.sum((actions / std) ** 2 + 2 * torch.log(std) + torch.log(torch.tensor(2 * torch.pi)), dim=-1)
        
        return actions, log_probs

class CriticNetwork(nn.Module):
    """Critic网络 - 价值函数网络"""
    
    def __init__(self, num_robots=4, lidar_dim=360, target_info_dim=3):
        super(CriticNetwork, self).__init__()
        
        self.num_robots = num_robots
        self.lidar_extractor = LidarFeatureExtractor(input_dim=lidar_dim, output_dim=64)
        
        # 状态价值网络
        self.value_net = nn.Sequential(
            nn.Linear(num_robots * (64 + target_info_dim), 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)  # 输出状态价值
        )
    
    def forward(self, lidar_data, target_info):
        """计算状态价值"""
        # 提取激光雷达特征
        lidar_features = self.lidar_extractor(lidar_data)
        
        # 组合所有机器人特征
        combined_features = torch.cat([lidar_features, target_info], dim=-1)
        batch_size = combined_features.size(0)
        flattened_features = combined_features.view(batch_size, -1)
        
        # 计算价值
        value = self.value_net(flattened_features)
        
        return value