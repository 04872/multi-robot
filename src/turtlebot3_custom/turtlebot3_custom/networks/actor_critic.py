import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from turtlebot3_custom.config.hyperparameters import Hyperparameters as HP
from turtlebot3_custom.config.network_params import NetworkParams as NP

class FeatureExtractor(nn.Module):
    """共享的特征提取网络"""
    def __init__(self, laser_dim=NP.LASER_RAYS * HP.LASER_HISTORY):
        super(FeatureExtractor, self).__init__()
        
        # 激光数据处理部分
        self.conv1 = nn.Conv1d(HP.LASER_HISTORY, 32, 5, stride=2)
        self.conv2 = nn.Conv1d(32, 32, 3, stride=2)
        
        # 计算卷积后的尺寸
        self.conv_output_dim = self._get_conv_output(laser_dim)
        
        # 全连接层
        self.fc_laser = nn.Linear(self.conv_output_dim, 256)
        self.fc_goal = nn.Linear(NP.GOAL_DIM, 64)
        self.fc_velocity = nn.Linear(NP.VELOCITY_DIM, 64)
        
        # 合并层
        self.fc_merge = nn.Linear(256 + 64 + 64, HP.HIDDEN_SIZE)
        
    def _get_conv_output(self, input_dim):
        with torch.no_grad():
            # 计算卷积层输出尺寸
            x = torch.zeros(1, HP.LASER_HISTORY, input_dim)
            x = F.relu(self.conv1(x))
            x = F.relu(self.conv2(x))
            return x.reshape(1, -1).size(1)
    def forward(self, laser_scan, goal_position, current_velocity):
        # 保存原始维度信息
        original_laser_dim = laser_scan.dim()
        original_goal_dim = goal_position.dim()
        original_vel_dim = current_velocity.dim()

        # 确保所有输入都有批量维度
        if laser_scan.dim() == 1:
            batch_size = 1
            laser_scan = laser_scan.unsqueeze(0).unsqueeze(0)  # [1, 1, features]
        elif laser_scan.dim() == 2:
            batch_size = laser_scan.size(0)
            laser_scan = laser_scan.unsqueeze(1)  # [batch, 1, features]
        else:
            batch_size = laser_scan.size(0)
        
        if goal_position.dim() == 1:
            goal_position = goal_position.unsqueeze(0)  # [1, features]
        
        if current_velocity.dim() == 1:
            current_velocity = current_velocity.unsqueeze(0)  # [1, features]
        
        # 处理激光数据
        x_laser = F.relu(self.conv1(laser_scan))
        x_laser = F.relu(self.conv2(x_laser))
        x_laser = x_laser.reshape(batch_size, -1)
        x_laser = F.relu(self.fc_laser(x_laser))
        
        # 处理目标位置和速度
        x_goal = F.relu(self.fc_goal(goal_position))
        x_velocity = F.relu(self.fc_velocity(current_velocity))
        
        # 合并特征
        x = torch.cat([x_laser, x_goal, x_velocity], dim=1)
        features = F.relu(self.fc_merge(x))
        
        # 如果是单个样本，移除批量维度
        if original_laser_dim == 1 and original_goal_dim == 1 and original_vel_dim == 1:
            features = features.squeeze(0)
        
        return features

class ActorNetwork(nn.Module):
    """Actor网络 - 输出动作"""
    def __init__(self, feature_extractor):
        super(ActorNetwork, self).__init__()
        self.feature_extractor = feature_extractor
        self.fc_policy = nn.Linear(HP.HIDDEN_SIZE, 2)  # 线速度和角速度
        
        # 动作标准差（可学习参数）
        self.log_std = nn.Parameter(torch.zeros(2))
        
    def forward(self, laser_scan, goal_position, current_velocity):
        features = self.feature_extractor(laser_scan, goal_position, current_velocity)
        
        # 策略输出
        action_mean = self.fc_policy(features)
        action_mean = torch.tanh(action_mean)
        # print(action_mean.shape)

        # # 调整输出范围
        # linear_mean = (action_mean[0] + 1) * 0.5  # [0, 1]
        # angular_mean = action_mean[1]  # [-1, 1]
        # action_mean = torch.stack([linear_mean, angular_mean])
        
        return action_mean, self.log_std.exp()

class CriticNetwork(nn.Module):
    """Critic网络 - 输出状态值函数"""
    def __init__(self, feature_extractor):
        super(CriticNetwork, self).__init__()
        self.feature_extractor = feature_extractor
        self.fc_value = nn.Linear(HP.HIDDEN_SIZE, 1)
        
    def forward(self, laser_scan, goal_position, current_velocity):
        features = self.feature_extractor(laser_scan, goal_position, current_velocity)
        value = self.fc_value(features)
        return value

# 修改这里：让ActorCritic继承nn.Module
class ActorCritic(nn.Module):  # 添加nn.Module继承
    def __init__(self, laser_dim=NP.LASER_RAYS * HP.LASER_HISTORY):
        super(ActorCritic, self).__init__()  # 调用父类初始化
        
        # 共享的特征提取器
        self.feature_extractor = FeatureExtractor(laser_dim)
        
        # 独立的Actor和Critic网络
        self.actor = ActorNetwork(self.feature_extractor)
        self.critic = CriticNetwork(self.feature_extractor)
        
    def act(self, laser_scan, goal_position, current_velocity):
        with torch.no_grad():
            # Actor输出动作
            action_mean, action_std = self.actor(laser_scan, goal_position, current_velocity)
            
            # Critic输出状态值
            value = self.critic(laser_scan, goal_position, current_velocity)
            
            dist = torch.distributions.Normal(action_mean, action_std)
            # 在训练时添加探索噪声
            if self.actor.training:  # 使用self.training而不是self.actor.training
                action = dist.sample()
            else:
                action = action_mean
            # 计算动作对数概率
            log_prob = dist.log_prob(action).sum(dim=-1)

            # 限制动作范围
            linear_vel = torch.clamp(action[0], *NP.LINEAR_VEL_RANGE)
            angular_vel = torch.clamp(action[1], *NP.ANGULAR_VEL_RANGE)
            new_action = torch.stack([linear_vel, angular_vel])
            return new_action, value.squeeze(-1), log_prob
            
    def evaluate_actions(self, laser_scan, goal_position, current_velocity, actions):
        # Actor评估动作
        action_mean, action_std = self.actor(laser_scan, goal_position, current_velocity)
        # Critic评估状态值
        value = self.critic(laser_scan, goal_position, current_velocity)
        # 计算动作的概率和熵
        dist = torch.distributions.Normal(action_mean, action_std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().mean()
        
        return log_prob, entropy, value.squeeze(-1)
        
    def get_value(self, laser_scan, goal_position, current_velocity):
        """仅获取状态值，不计算动作"""
        with torch.no_grad():
            value = self.critic(laser_scan, goal_position, current_velocity)
            return value.squeeze(-1)
            
    # 可选：添加forward方法以支持直接调用模型
    def forward(self, laser_scan, goal_position, current_velocity):
        return self.act(laser_scan, goal_position, current_velocity)