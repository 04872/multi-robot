#!/usr/bin/env python3
# 不采用
import sys
import os
import rospy
import time
import torch

# 添加src目录到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

# 导入自定义模块
from networks.actor_critic import ActorNetwork
from environment.ros_environment import TurtleBot3MultiRobotEnv


def test_trained_model():
    """测试训练好的模型"""
    rospy.init_node('test_trained_model')
    
    # 创建环境
    env = TurtleBot3MultiRobotEnv(num_robots=4, radius=2.0)
    
    # 创建Actor网络
    actor = ActorNetwork(num_robots=4)
    
    # 加载训练好的模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor.load_state_dict(torch.load("saved_models/actor_iteration_final.pth", map_location=device))
    actor.to(device)
    actor.eval()  # 设置为评估模式
    
    print("开始测试训练好的模型...")
    
    num_test_episodes = 10
    total_success = 0
    
    for episode in range(num_test_episodes):
        env.reset()
        lidar_obs, target_obs = env.get_observations()
        
        episode_reward = 0
        episode_steps = 0
        max_steps = 1000
        
        for step in range(max_steps):
            # 使用确定性策略
            lidar_tensor = torch.FloatTensor(lidar_obs).unsqueeze(0).to(device)
            target_tensor = torch.FloatTensor(target_obs).unsqueeze(0).to(device)
            
            with torch.no_grad():
                actions, _ = actor.get_action_with_log_prob(lidar_tensor, target_tensor)
                actions_np = actions.squeeze(0).cpu().numpy()
            
            # 执行动作
            env.execute_actions(actions_np)
            time.sleep(0.05)
            
            # 获取新状态和奖励
            next_lidar_obs, next_target_obs = env.get_observations()
            reward = env.compute_reward()
            done = env.is_done()
            
            episode_reward += reward
            episode_steps += 1
            
            lidar_obs, target_obs = next_lidar_obs, next_target_obs
            
            if done:
                break
        
        episode_info = env.get_episode_info()
        success = episode_info['success_rate'] > 0.8  # 成功率阈值
        
        if success:
            total_success += 1
        
        print(f"测试回合 {episode + 1}: "
              f"奖励 = {episode_reward:.2f}, "
              f"成功率 = {episode_info['success_rate']:.2f}, "
              f"步数 = {episode_steps}, "
              f"成功 = {'是' if success else '否'}")
    
    overall_success_rate = total_success / num_test_episodes
    print(f"\n总体测试结果: {total_success}/{num_test_episodes} 回合成功 "
          f"(成功率: {overall_success_rate:.2f})")

if __name__ == "__main__":
    test_trained_model()