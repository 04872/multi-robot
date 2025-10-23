#!/usr/bin/env python3
# 不采用
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class LidarFeatureExtractor(nn.Module):
    """处理激光雷达数据的CNN网络"""
    
    def __init__(self, input_dim=360, output_dim=64):
        super(LidarFeatureExtractor, self).__init__()
        
        self.input_dim = input_dim
        
        # 1D CNN处理激光雷达数据
        self.conv_layers = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            
            nn.AdaptiveAvgPool1d(16)  # 自适应池化到固定大小
        )
        
        # 计算卷积输出维度
        conv_output_size = self._get_conv_output_size(input_dim)
        
        # 全连接层进一步提取特征
        self.fc_layers = nn.Sequential(
            nn.Linear(conv_output_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(128, output_dim),
            nn.Tanh()
        )
    
    def _get_conv_output_size(self, input_size):
        """计算卷积层输出维度"""
        with torch.no_grad():
            dummy_input = torch.zeros(1, 1, input_size)
            output = self.conv_layers(dummy_input)
            return output.view(1, -1).size(1)
    
    def forward(self, lidar_data):
        """
        前向传播
        lidar_data: [batch_size, 360] 或 [batch_size, num_robots, 360]
        """
        original_shape = lidar_data.shape
        
        if len(original_shape) == 2:
            # 单个机器人: [batch, 360] -> [batch, 1, 360]
            lidar_data = lidar_data.unsqueeze(1)
        elif len(original_shape) == 3:
            # 多个机器人: [batch, num_robots, 360] -> [batch * num_robots, 1, 360]
            batch_size, num_robots, lidar_dim = lidar_data.shape
            lidar_data = lidar_data.reshape(-1, 1, lidar_dim)
        
        # 通过卷积层
        conv_features = self.conv_layers(lidar_data)
        conv_features = conv_features.view(conv_features.size(0), -1)
        
        # 通过全连接层
        features = self.fc_layers(conv_features)
        
        if len(original_shape) == 3:
            # 恢复多机器人形状: [batch * num_robots, feature_dim] -> [batch, num_robots, feature_dim]
            features = features.view(batch_size, num_robots, -1)
        
        return features

class MultiRobotCoordinator(nn.Module):
    """多机器人协调网络"""
    
    def __init__(self, num_robots=4, lidar_feature_dim=64, target_info_dim=3):
        super(MultiRobotCoordinator, self).__init__()
        
        self.num_robots = num_robots
        self.per_robot_input_dim = lidar_feature_dim + target_info_dim
        
        # 每个机器人的独立策略头
        self.robot_policy_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.per_robot_input_dim, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 2)  # 输出线速度和角速度
            ) for _ in range(num_robots)
        ])
        
        # 全局协调网络
        self.global_coordinator = nn.Sequential(
            nn.Linear(num_robots * self.per_robot_input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_robots * 2)  # 输出所有机器人的协调动作
        )
        
        # 权重融合参数
        self.coordination_weight = nn.Parameter(torch.tensor(0.5))
    
    def forward(self, lidar_features, target_info):
        """
        lidar_features: [batch_size, num_robots, lidar_feature_dim]
        target_info: [batch_size, num_robots, target_info_dim]
        """
        batch_size = lidar_features.size(0)
        
        # 组合特征
        combined_features = torch.cat([lidar_features, target_info], dim=-1)
        
        # 独立策略输出
        individual_actions = []
        for i in range(self.num_robots):
            robot_features = combined_features[:, i, :]
            action = self.robot_policy_heads[i](robot_features)
            individual_actions.append(action)
        individual_actions = torch.stack(individual_actions, dim=1)  # [batch, num_robots, 2]
        
        # 全局协调输出
        global_features = combined_features.view(batch_size, -1)
        global_actions = self.global_coordinator(global_features)
        global_actions = global_actions.view(batch_size, self.num_robots, 2)
        
        # 融合独立和全局动作
        alpha = torch.sigmoid(self.coordination_weight)
        final_actions = alpha * individual_actions + (1 - alpha) * global_actions
        
        return final_actions