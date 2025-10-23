#!/usr/bin/env python3
# 不采用
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import time
import os

# 相对导入同一包内的模块
from ..networks.actor_critic import ActorNetwork, CriticNetwork

class CustomPPOTrainer:
    """完全自定义的PPO训练器"""
    
    def __init__(self, num_robots=4, learning_rate=3e-4, gamma=0.99, 
                 gae_lambda=0.95, clip_epsilon=0.2, ppo_epochs=10, 
                 batch_size=64):
        
        self.num_robots = num_robots
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        
        # 网络初始化
        self.actor = ActorNetwork(num_robots=num_robots)
        self.critic = CriticNetwork(num_robots=num_robots)
        
        # 优化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=learning_rate)
        
        # 经验缓冲区
        self.states_lidar = []
        self.states_target = []
        self.actions = []
        self.rewards = []
        self.next_states_lidar = []
        self.next_states_target = []
        self.dones = []
        self.log_probs = []
        self.values = []
        
        # 训练统计
        self.episode_rewards = []
        self.episode_lengths = []
        self.success_rates = []
        
        # 设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.actor.to(self.device)
        self.critic.to(self.device)
        
        print(f"使用设备: {self.device}")
    
    def collect_experience(self, env, num_steps=2048):
        """收集经验数据"""
        print("开始收集经验...")
        
        # 清空缓冲区
        self._clear_buffer()
        
        step_count = 0
        episode_reward = 0
        episode_steps = 0
        
        # 获取初始状态
        lidar_obs, target_obs = env.get_observations()
        
        while step_count < num_steps:
            # 转换为张量
            lidar_tensor = torch.FloatTensor(lidar_obs).unsqueeze(0).to(self.device)
            target_tensor = torch.FloatTensor(target_obs).unsqueeze(0).to(self.device)
            
            # 使用当前策略选择动作
            with torch.no_grad():
                actions, log_probs = self.actor.get_action_with_log_prob(lidar_tensor, target_tensor)
                value = self.critic(lidar_tensor, target_tensor)
                
                actions_np = actions.squeeze(0).cpu().numpy()
                log_probs_np = log_probs.squeeze(0).cpu().numpy()
                value_np = value.squeeze(0).cpu().numpy()
            
            # 添加探索噪声
            exploration_noise = np.random.normal(0, 0.1, size=actions_np.shape)
            actions_np = np.clip(actions_np + exploration_noise, -1, 1)
            
            # 执行动作
            env.execute_actions(actions_np)
            
            # 等待动作执行并获取新状态
            time.sleep(0.05)  # 50ms
            next_lidar_obs, next_target_obs = env.get_observations()
            reward = env.compute_reward()
            done = env.is_done()
            
            # 存储经验
            self.states_lidar.append(lidar_obs.copy())
            self.states_target.append(target_obs.copy())
            self.actions.append(actions_np.copy())
            self.rewards.append(reward)
            self.next_states_lidar.append(next_lidar_obs.copy())
            self.next_states_target.append(next_target_obs.copy())
            self.dones.append(done)
            self.log_probs.append(log_probs_np.copy())
            self.values.append(value_np.copy())
            
            # 更新状态
            lidar_obs, target_obs = next_lidar_obs, next_target_obs
            episode_reward += reward
            episode_steps += 1
            step_count += 1
            
            # 如果回合结束，重置环境
            if done:
                episode_info = env.get_episode_info()
                self.episode_rewards.append(episode_reward)
                self.episode_lengths.append(episode_steps)
                self.success_rates.append(episode_info['success_rate'])
                
                print(f"回合完成 - 奖励: {episode_reward:.2f}, "
                      f"步数: {episode_steps}, 成功率: {episode_info['success_rate']:.2f}")
                
                env.reset()
                lidar_obs, target_obs = env.get_observations()
                episode_reward = 0
                episode_steps = 0
        
        print(f"经验收集完成，共 {len(self.states_lidar)} 个样本")
    
    def compute_advantages_and_returns(self):
        """计算优势函数和回报"""
        states_lidar = np.array(self.states_lidar)
        states_target = np.array(self.states_target)
        rewards = np.array(self.rewards)
        dones = np.array(self.dones)
        values = np.array(self.values)
        
        # 计算最后一个状态的价值
        with torch.no_grad():
            last_lidar = torch.FloatTensor(self.next_states_lidar[-1]).unsqueeze(0).to(self.device)
            last_target = torch.FloatTensor(self.next_states_target[-1]).unsqueeze(0).to(self.device)
            last_value = self.critic(last_lidar, last_target).squeeze(0).cpu().numpy()
        
        # 使用GAE计算优势函数
        advantages = np.zeros_like(rewards)
        returns = np.zeros_like(rewards)
        
        last_advantage = 0
        last_return = last_value
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = last_value
                next_non_terminal = 1.0 - dones[t]
            else:
                next_value = values[t + 1]
                next_non_terminal = 1.0 - dones[t]
            
            delta = rewards[t] + self.gamma * next_value * next_non_terminal - values[t]
            advantages[t] = delta + self.gamma * self.gae_lambda * next_non_terminal * last_advantage
            last_advantage = advantages[t]
            
            returns[t] = advantages[t] + values[t]
        
        # 标准化优势函数
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return advantages, returns
    
    def update_policy(self):
        """更新策略网络和价值网络"""
        if len(self.states_lidar) == 0:
            print("没有经验数据可用于更新")
            return
        
        print("开始策略更新...")
        
        # 计算优势函数和回报
        advantages, returns = self.compute_advantages_and_returns()
        
        # 转换为张量
        states_lidar_tensor = torch.FloatTensor(np.array(self.states_lidar)).to(self.device)
        states_target_tensor = torch.FloatTensor(np.array(self.states_target)).to(self.device)
        actions_tensor = torch.FloatTensor(np.array(self.actions)).to(self.device)
        old_log_probs_tensor = torch.FloatTensor(np.array(self.log_probs)).to(self.device)
        advantages_tensor = torch.FloatTensor(advantages).to(self.device)
        returns_tensor = torch.FloatTensor(returns).to(self.device)
        
        # 多轮PPO更新
        for epoch in range(self.ppo_epochs):
            # 随机打乱数据
            indices = torch.randperm(len(states_lidar_tensor))
            
            # 小批量更新
            for start in range(0, len(indices), self.batch_size):
                end = start + self.batch_size
                batch_indices = indices[start:end]
                
                # 获取小批量数据
                batch_lidar = states_lidar_tensor[batch_indices]
                batch_target = states_target_tensor[batch_indices]
                batch_actions = actions_tensor[batch_indices]
                batch_old_log_probs = old_log_probs_tensor[batch_indices]
                batch_advantages = advantages_tensor[batch_indices]
                batch_returns = returns_tensor[batch_indices]
                
                # 计算新策略的动作和对数概率
                new_actions, new_log_probs = self.actor.get_action_with_log_prob(batch_lidar, batch_target)
                
                # 计算概率比率
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                
                # PPO裁剪目标
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean()
                
                # 价值函数损失
                current_values = self.critic(batch_lidar, batch_target).squeeze()
                critic_loss = nn.MSELoss()(current_values, batch_returns)
                
                # 熵奖励（鼓励探索）
                entropy = -new_log_probs.mean()
                entropy_bonus = 0.01 * entropy
                
                # 总损失
                total_actor_loss = actor_loss - entropy_bonus
                
                # 更新Actor
                self.actor_optimizer.zero_grad()
                total_actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_optimizer.step()
                
                # 更新Critic
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.critic_optimizer.step()
            
            print(f"PPO Epoch {epoch + 1}/{self.ppo_epochs} 完成")
        
        print("策略更新完成")
    
    def train(self, env, total_iterations=1000, steps_per_iteration=2048):
        """主训练循环"""
        print("开始训练...")
        
        start_time = time.time()
        
        for iteration in range(total_iterations):
            print(f"\n=== 迭代 {iteration + 1}/{total_iterations} ===")
            
            # 收集经验
            self.collect_experience(env, num_steps=steps_per_iteration)
            
            # 更新策略
            self.update_policy()
            
            # 定期评估和保存
            if (iteration + 1) % 50 == 0:
                self.evaluate_policy(env, num_episodes=5)
                self.save_models(iteration + 1)
                
                # 打印训练统计
                if len(self.episode_rewards) > 0:
                    avg_reward = np.mean(self.episode_rewards[-10:])  # 最近10个回合
                    avg_success = np.mean(self.success_rates[-10:])
                    print(f"最近10回合平均奖励: {avg_reward:.2f}, 平均成功率: {avg_success:.2f}")
        
        total_time = time.time() - start_time
        print(f"\n训练完成! 总时间: {total_time:.2f} 秒")
        
        # 保存最终模型
        self.save_models("final")
        
        # 绘制训练曲线
        self.plot_training_progress()
    
    def evaluate_policy(self, env, num_episodes=5):
        """评估当前策略"""
        print(f"评估策略，运行 {num_episodes} 个测试回合...")
        
        test_rewards = []
        test_success_rates = []
        
        for episode in range(num_episodes):
            env.reset()
            lidar_obs, target_obs = env.get_observations()
            
            episode_reward = 0
            episode_steps = 0
            max_steps = 500  # 最大步数
            
            for step in range(max_steps):
                # 使用确定性策略
                lidar_tensor = torch.FloatTensor(lidar_obs).unsqueeze(0).to(self.device)
                target_tensor = torch.FloatTensor(target_obs).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    actions, _ = self.actor.get_action_with_log_prob(lidar_tensor, target_tensor)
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
            test_rewards.append(episode_reward)
            test_success_rates.append(episode_info['success_rate'])
            
            print(f"测试回合 {episode + 1}: 奖励 = {episode_reward:.2f}, "
                  f"成功率 = {episode_info['success_rate']:.2f}, 步数 = {episode_steps}")
        
        avg_reward = np.mean(test_rewards)
        avg_success = np.mean(test_success_rates)
        
        print(f"测试结果 - 平均奖励: {avg_reward:.2f}, 平均成功率: {avg_success:.2f}")
        
        return avg_reward, avg_success
    
    def save_models(self, iteration):
        """保存模型"""
        model_dir = "saved_models"
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
        
        actor_path = os.path.join(model_dir, f"actor_iteration_{iteration}.pth")
        critic_path = os.path.join(model_dir, f"critic_iteration_{iteration}.pth")
        
        torch.save(self.actor.state_dict(), actor_path)
        torch.save(self.critic.state_dict(), critic_path)
        
        print(f"模型已保存: {actor_path}, {critic_path}")
    
    def load_models(self, iteration):
        """加载模型"""
        model_dir = "saved_models"
        actor_path = os.path.join(model_dir, f"actor_iteration_{iteration}.pth")
        critic_path = os.path.join(model_dir, f"critic_iteration_{iteration}.pth")
        
        if os.path.exists(actor_path) and os.path.exists(critic_path):
            self.actor.load_state_dict(torch.load(actor_path, map_location=self.device))
            self.critic.load_state_dict(torch.load(critic_path, map_location=self.device))
            print(f"模型已加载: {actor_path}, {critic_path}")
        else:
            print("模型文件不存在")
    
    def plot_training_progress(self):
        """绘制训练进度图"""
        if len(self.episode_rewards) == 0:
            print("没有训练数据可绘制")
            return
        
        plt.figure(figsize=(12, 8))
        
        # 奖励曲线
        plt.subplot(2, 2, 1)
        plt.plot(self.episode_rewards)
        plt.title('Episode Rewards')
        plt.xlabel('Episode')
        plt.ylabel('Reward')
        plt.grid(True)
        
        # 成功率曲线
        plt.subplot(2, 2, 2)
        plt.plot(self.success_rates)
        plt.title('Success Rates')
        plt.xlabel('Episode')
        plt.ylabel('Success Rate')
        plt.grid(True)
        
        # 回合长度
        plt.subplot(2, 2, 3)
        plt.plot(self.episode_lengths)
        plt.title('Episode Lengths')
        plt.xlabel('Episode')
        plt.ylabel('Steps')
        plt.grid(True)
        
        # 滑动平均奖励
        plt.subplot(2, 2, 4)
        window_size = min(50, len(self.episode_rewards) // 10)
        if window_size > 1:
            moving_avg = np.convolve(self.episode_rewards, np.ones(window_size)/window_size, mode='valid')
            plt.plot(range(window_size-1, len(self.episode_rewards)), moving_avg)
            plt.title(f'Moving Average Reward (window={window_size})')
            plt.xlabel('Episode')
            plt.ylabel('Reward')
            plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('training_progress.png')
        plt.show()
    
    def _clear_buffer(self):
        """清空经验缓冲区"""
        self.states_lidar.clear()
        self.states_target.clear()
        self.actions.clear()
        self.rewards.clear()
        self.next_states_lidar.clear()
        self.next_states_target.clear()
        self.dones.clear()
        self.log_probs.clear()
        self.values.clear()