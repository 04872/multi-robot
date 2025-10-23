import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from collections import deque
import time
import json
import os

from turtlebot3_custom.networks.actor_critic import ActorCritic
from turtlebot3_custom.utils.replay_buffer import ReplayBuffer
from turtlebot3_custom.config.hyperparameters import Hyperparameters as HP
from turtlebot3_custom.utils.training_logger import TrainingLogger
class PPOTrainer:
    def __init__(self, env, checkpoint_dir="checkpoints", device='cuda' if torch.cuda.is_available() else 'cpu',writer=None):
        self.env = env
        self.device = device
        self.writer = writer
        # 初始化网络
        obs_dim = env.get_observation_space()[0]
        self.actor_critic = ActorCritic().to(device)
        
        # 使用单个优化器
        # self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=HP.LEARNING_RATE)
        self.checkpoint_dir = checkpoint_dir
        # 分别的优化器
        self.actor_optimizer = optim.Adam(
            list(self.actor_critic.actor.parameters()) + 
            list(self.actor_critic.feature_extractor.parameters()), 
            lr=HP.PI_LEARNING_RATE
        )
        self.critic_optimizer = optim.Adam(
            list(self.actor_critic.critic.parameters()) + 
            list(self.actor_critic.feature_extractor.parameters()), 
            lr=HP.V_LEARNING_RATE
        )
        
        # 经验回放缓冲区
        self.buffer = ReplayBuffer(HP.NUM_STEPS, HP.NUM_ROBOTS, obs_dim, 2)
        
        # 训练统计
        self.episode_rewards = deque(maxlen=100)
        self.best_reward = -float('inf')
        self.start_iteration = 0  # 起始迭代次数
        self.total_timesteps = 0  # 总时间步数
        self.total_episodes = 0

        # 初始化训练记录器
        self.logger = TrainingLogger(os.path.join(checkpoint_dir, "training_logs"))

    def train(self, num_iterations=HP.NUM_ITERATIONS, resume=True):
        print("开始PPO训练...")
        # 保存训练配置
        self.save_training_config()
        # 尝试恢复训练
        if resume:
            if not self.load_checkpoint():
                print("从头开始训练")
        # 计算实际需要训练的迭代次数
        actual_iterations = num_iterations - self.start_iteration
        if actual_iterations <= 0:
            print(f"训练已完成，目标迭代次数: {num_iterations}, 当前迭代: {self.start_iteration}")
            return
        print(f"计划训练 {actual_iterations} 次迭代 (从 {self.start_iteration} 到 {num_iterations})")
        try:
            for iteration in range(self.start_iteration, num_iterations):
                start_time = time.time()
                # 设置为训练模式
                self.actor_critic.actor.train()
                self.actor_critic.critic.train()
                self.actor_critic.feature_extractor.train()
                
                # 收集经验
                buffer = self.collect_rollouts()
                
                # 准备训练数据
                batch = buffer.sample()
                
                # 计算优势函数和回报
                print("计算优势函数和回报")
                advantages, returns = self.compute_advantages(
                    batch['rewards'], batch['values'], batch['dones'], 0
                )
                batch['advantages'] = advantages
                batch['returns'] = returns
                
                # 更新策略
                self.update(batch)
                
                # 清空缓冲区
                buffer.clear()
                # 记录训练迭代
                self.logger.log_training_iteration(iteration, self.total_timesteps)
                # 打印训练信息
                if iteration % 10 == 0:
                    avg_reward = np.mean(self.episode_rewards) if self.episode_rewards else 0
                    print(f"Iteration {iteration}, Avg Reward: {avg_reward:.2f}, "
                          f"Time: {time.time() - start_time:.2f}s, Total Timesteps: {self.total_timesteps}")
                
                # 保存检查点
                if iteration % 50 == 0:
                    is_best = False
                    if self.episode_rewards:
                        current_avg = np.mean(self.episode_rewards)
                        if current_avg > self.best_reward:
                            self.best_reward = current_avg
                            is_best = True
                    
                    self.save_checkpoint(iteration, is_best)
            # 训练完成后生成图表和最终统计
            self.logger.generate_plots()
            self.logger.print_final_statistics()
            # 训练完成，保存最终模型
            print("训练完成!")
            self.save_checkpoint(num_iterations, is_best=False)
            self.save_model("final_model.pth")
            
        except KeyboardInterrupt:
            print("\n训练被中断，正在保存检查点...")
            # 保存当前状态
            self.save_checkpoint(self.start_iteration, is_best=False)
            print("检查点已保存，可以稍后恢复训练")
            raise
        
        except Exception as e:
            print(f"\n训练过程中出现错误: {e}")
            print("正在保存检查点...")
            self.save_checkpoint(self.start_iteration, is_best=False)
            print("检查点已保存")
            raise

    def collect_rollouts(self):
        obs = self.env.reset()
        episode_rewards = np.zeros(HP.NUM_ROBOTS)
        episode_start_time = time.time()
        episode_steps = np.zeros(HP.NUM_ROBOTS)
        print("一次 collect, 正在收集数据")
        for step in range(HP.NUM_STEPS):
            # 为每个机器人选择动作
            actions_np = []
            values_np = []
            log_probs_np = []
            # print(f"正在第{step}步")
            for i, robot_obs in enumerate(obs):
                # 将单个机器人的观测转换为tensor
                laser_scan = torch.FloatTensor(robot_obs[0]).to(self.device)
                goal_position = torch.FloatTensor(robot_obs[1]).to(self.device)
                velocity = torch.FloatTensor(robot_obs[2]).to(self.device)
                
                # 为单个机器人选择动作
                with torch.no_grad():
                    action, value, log_prob = self.actor_critic.act(laser_scan, goal_position, velocity)
                    actions_np.append(action.cpu().numpy())
                    values_np.append(value.cpu().numpy())
                    log_probs_np.append(log_prob.cpu().numpy())
            
            # 将所有动作转换为数组
            actions_np = np.array(actions_np)
            values_np = np.array(values_np)
            log_probs_np = np.array(log_probs_np)
            
            # 批量执行所有机器人的动作
            next_obs, rewards, dones, infos = self.env.step(actions_np)
            
            # 存储所有机器人的经验到缓冲区
            for i in range(HP.NUM_ROBOTS):
                self.buffer.add(
                    obs[i],           # 当前状态
                    actions_np[i],    # 执行的动作
                    rewards[i],       # 获得的奖励
                    values_np[i],     # 状态价值估计
                    dones[i],          # 是否结束
                    log_probs_np[i]  # 动作的对数概率
                )
                episode_rewards[i] += rewards[i]
                
            obs = next_obs
            self.total_timesteps += HP.NUM_ROBOTS  # 更新总时间步数
            # 如果所有有机器人完成或者存在机器人发生碰撞、越界或者超时，重置环境
            success, reset_tag = self._check_success(infos)
            # print(f"重置标志:{reset_tag}")
            if reset_tag:
                episode_time = time.time() - episode_start_time
                episode_reward = np.mean(episode_rewards)#???
                path_length = np.mean(episode_steps[dones])

                # 记录episode
                self.total_episodes += 1
                self.episode_rewards.append(episode_reward)
                self.logger.log_episode(
                    self.total_episodes, episode_reward, episode_time, 
                    success, path_length
                )

                obs = self.env.reset()
                episode_rewards = np.zeros(HP.NUM_ROBOTS)
                break
                
        return self.buffer
    def update(self, batch):
        laser_scans = torch.FloatTensor(batch['laser_scans']).to(self.device)
        goal_positions = torch.FloatTensor(batch['goal_positions']).to(self.device)
        velocities = torch.FloatTensor(batch['velocities']).to(self.device)
        actions = torch.FloatTensor(batch['actions']).to(self.device)
        old_log_probs = torch.FloatTensor(batch['log_probs']).to(self.device)
        advantages = torch.FloatTensor(batch['advantages']).to(self.device)
        returns = torch.FloatTensor(batch['returns']).to(self.device)
        values = torch.FloatTensor(batch['values']).to(self.device)
        
        # 归一化优势函数
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        for epoch in range(HP.PPO_EPOCHS):
            # 随机打乱数据
            indices = torch.randperm(laser_scans.size(0))
            
            for start in range(0, laser_scans.size(0), HP.MINI_BATCH_SIZE):
                end = start + HP.MINI_BATCH_SIZE
                mini_batch_indices = indices[start:end]
                
                # 获取小批量数据
                mini_laser = laser_scans[mini_batch_indices]
                mini_goal = goal_positions[mini_batch_indices]
                mini_vel = velocities[mini_batch_indices]
                mini_actions = actions[mini_batch_indices]
                mini_old_log_probs = old_log_probs[mini_batch_indices]
                mini_advantages = advantages[mini_batch_indices]
                mini_returns = returns[mini_batch_indices]
                
                # 1. 更新Actor网络
                self.actor_optimizer.zero_grad()
                actor_loss = self.compute_actor_loss(
                    mini_laser, mini_goal, mini_vel, 
                    mini_actions, mini_old_log_probs, mini_advantages
                )
                actor_loss.backward()
                # if epoch % 1 == 0 and start == 0:  # 只在第一个mini-batch的第一个epoch检查
                #     print("\n" + "="*50)
                #     print("ACTOR GRADIENT ANALYSIS:")
                #     print("="*50)
                #     self._analyze_gradients(
                #         list(self.actor_critic.actor.parameters()) + 
                #         list(self.actor_critic.feature_extractor.parameters()),
                #         "Actor"
                #     )
                
                torch.nn.utils.clip_grad_norm_(
                    list(self.actor_critic.actor.parameters()) + 
                    list(self.actor_critic.feature_extractor.parameters()), 
                    HP.MAX_GRAD_NORM
                )
                self.actor_optimizer.step()
                

                # 2. 更新Critic网络
                self.critic_optimizer.zero_grad()
                value_loss = self.compute_critic_loss(
                    mini_laser, mini_goal, mini_vel, mini_returns
                )
                value_loss.backward()
                # if epoch % 1 == 0 and start == 0:  # 只在第一个mini-batch的第一个epoch检查
                #     print("\n" + "="*50)
                #     print("CRITIC GRADIENT ANALYSIS:")
                #     print("="*50)
                #     self._analyze_gradients(
                #         list(self.actor_critic.critic.parameters()) + 
                #         list(self.actor_critic.feature_extractor.parameters()),
                #         "Critic"
                #     )
                torch.nn.utils.clip_grad_norm_(
                    list(self.actor_critic.critic.parameters()) + 
                    list(self.actor_critic.feature_extractor.parameters()), 
                    HP.MAX_GRAD_NORM
                )
                self.critic_optimizer.step()
                
            # 打印训练信息
            if epoch % 2 == 0:
                # print(f"Epoch {epoch}: Actor Loss: {actor_loss.item():.4f}, "
                #       f"Critic Loss: {value_loss.item():.4f}, Entropy: {entropy.item():.4f}")
                print(f"Epoch {epoch}: Actor Loss: {actor_loss.item():.4f}, "
                      f"Critic Loss: {value_loss.item():.4f}")
    def _analyze_gradients(self, parameters, network_name):
        """分析梯度属性"""
        total_norm = 0
        zero_grad_count = 0
        total_params = 0
        
        print(f"\n{network_name} Network Gradient Analysis:")
        print("-" * 40)
        
        for i, param in enumerate(parameters):
            if param.requires_grad:
                total_params += 1
                if param.grad is not None:
                    grad_norm = param.grad.norm().item()
                    total_norm += grad_norm ** 2
                    
                    # 检查梯度是否为0
                    if grad_norm == 0:
                        zero_grad_count += 1
                        status = "ZERO GRADIENT"
                    else:
                        status = "OK"
                    
                    # # 打印重要层的梯度信息
                    # if hasattr(param, 'name'):
                    #     param_name = param.name
                    # else:
                    #     # 尝试从参数形状推断层类型
                    #     if len(param.shape) == 2:  # 线性层权重
                    #         param_name = f"Linear_{param.shape[0]}x{param.shape[1]}"
                    #     elif len(param.shape) == 1:  # 偏置
                    #         param_name = f"Bias_{param.shape[0]}"
                    #     else:
                    #         param_name = f"Param_{i}"
                    
                    # print(f"{status} | {param_name:30} | Norm: {grad_norm:.6f}")
                    
                    # 打印梯度的统计信息
                    grad_data = param.grad.data.cpu().numpy()
                    print(f"    Stats: mean={grad_data.mean():.6f}, std={grad_data.std():.6f}, "
                        f"min={grad_data.min():.6f}, max={grad_data.max():.6f}")
                else:
                    zero_grad_count += 1
                    print(f"NO GRADIENT  | Param_{i:30} | No gradient computed")
        
        total_norm = total_norm ** 0.5
        print("-" * 40)
        print(f"Total Gradient Norm: {total_norm:.6f}")
        print(f"Parameters with zero gradients: {zero_grad_count}/{total_params}")
        print(f"Percentage: {zero_grad_count/total_params*100:.2f}%")
        
        if zero_grad_count == total_params:
            print("CRITICAL: ALL GRADIENTS ARE ZERO!")
        elif zero_grad_count > total_params * 0.5:
            print("WARNING: More than 50% gradients are zero!")
    def _check_success(self, infos):
        # print("检查所有机器人的状态")
        all_success = True
        reset_tag = False
        for i, info in enumerate(infos):
            robot_success = info.get('success')# 检查该机器人是否成功完成任务
            collision = info.get('collision')# 检查是否发生碰撞
            out_of_bound = info.get('out_of_bound')# 检查是否超出边界
            time_error = info.get('time_error')
            # 该机器人成功条件：完成任务且没有碰撞且没有超出边界且未超时
            if collision or out_of_bound or time_error:
                print(info)
                reset_tag = True
            if not robot_success:
                all_success = False
                # if isinstance(info, dict):
                #     robot_success = info.get('success')# 检查该机器人是否成功完成任务
                #     collision = info.get('collision')# 检查是否发生碰撞
                #     out_of_bound = info.get('out_of_bound')# 检查是否超出边界
                #     time_error = info.get('time_error')
                #     # 该机器人成功条件：完成任务且没有碰撞且没有超出边界且未超时
                #     if collision or out_of_bound or time_error:
                #         reset_tag = True
                #     if not robot_success:
                #         all_success = False
                #         break
        # 处理单个机器人和多机器人的情况
        # if hasattr(infos, '__len__') and len(infos) > 0:
        #     # 多机器人情况
        #     for i, info in enumerate(infos):
        #         if isinstance(info, dict):
        #             robot_success = info.get('success', False)# 检查该机器人是否成功完成任务
        #             collision = info.get('collision', False)# 检查是否发生碰撞
        #             out_of_bound = info.get('out_of_bound', False)# 检查是否超出边界
        #             time_error = info.get('time_error', False)
        #             # 该机器人成功条件：完成任务且没有碰撞且没有超出边界且未超时
        #             if collision or out_of_bound or time_error:
        #                 reset_tag = True
        #             if not robot_success:
        #                 all_success = False
        #                 break
        #         else:
        #             # 如果info不是字典，保守估计为失败
        #             all_success = False
        #             reset_tag = True
        #             break
        # else:
        #     # 单机器人情况或其他情况
        #     all_success = False
        #     reset_tag = True
        
        if all_success:
            reset_tag = True
        return all_success,reset_tag                
    def compute_advantages(self, rewards, values, dones, next_value):
        advantages = np.zeros_like(rewards)
        last_advantage = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = next_value
            else:
                next_value = values[t + 1] * (1 - dones[t])
                
            delta = rewards[t] + HP.GAMMA * next_value - values[t]
            advantages[t] = delta + HP.GAMMA * HP.LAMBDA * (1 - dones[t]) * last_advantage
            last_advantage = advantages[t]
            
        returns = advantages + values
        return advantages, returns    
    def compute_actor_loss(self, laser_scans, goal_positions, velocities, actions, old_log_probs, advantages):
        # 评估当前策略（只计算Actor相关部分）
        # with torch.no_grad():
            # 获取特征（不计算梯度，因为Critic可能也需要）
            # features = self.actor_critic.feature_extractor(laser_scans, goal_positions, velocities)
        # 使用特征计算Actor输出
        action_mean, action_std = self.actor_critic.actor(laser_scans, goal_positions, velocities)
        
        # 计算动作的概率分布
        dist = torch.distributions.Normal(action_mean, action_std)
        log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().mean()
        
        # PPO Actor损失计算
        ratio = torch.exp(log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - HP.CLIP_EPSILON, 1 + HP.CLIP_EPSILON) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()
        
        # 熵正则化
        entropy_loss = -HP.ENTROPY_COEF * entropy
        
        return policy_loss + entropy_loss

    def compute_critic_loss(self, laser_scans, goal_positions, velocities, returns):
        # 评估价值函数
        # features = self.actor_critic.feature_extractor(laser_scans, goal_positions, velocities)
        new_values = self.actor_critic.critic(laser_scans, goal_positions, velocities).squeeze(-1)
        
        # Critic损失
        value_loss = F.mse_loss(new_values, returns)
        
        return value_loss            
    
    def save_model(self, filename):
        """保存最终模型"""
        model_path = os.path.join(self.checkpoint_dir, filename)
        torch.save({
            'model_state_dict': self.actor_critic.state_dict(),
            'best_reward': self.best_reward,
            'hyperparameters': {
                'pi_learning_rate': HP.PI_LEARNING_RATE,
                'v_learning_rate': HP.V_LEARNING_RATE,
                'gamma': HP.GAMMA,
                'clip_epsilon': HP.CLIP_EPSILON,
            }
        }, model_path)
        print(f"最终模型已保存: {model_path}")
    def load_checkpoint(self, checkpoint_path=None):
        """加载检查点，如果未指定路径则自动查找最新检查点"""
        if checkpoint_path is None:
            # 自动查找最新的检查点文件
            checkpoint_files = [f for f in os.listdir(self.checkpoint_dir) 
                              if f.startswith('checkpoint_') and f.endswith('.pth')]
            if not checkpoint_files:
                print("未找到检查点文件，从头开始训练")
                return False
            # 过滤掉非数字迭代次数的文件（如latest、best等）
            numeric_checkpoints = []
            for f in checkpoint_files:
                try:
                    # 提取数字部分：从 'checkpoint_' 后面到 '.pth' 前面的部分
                    iteration_num = f.replace('checkpoint_', '').replace('.pth', '')
                    # 尝试转换为整数，如果成功则添加到列表
                    int(iteration_num)
                    numeric_checkpoints.append(f)
                except ValueError:
                    # 如果转换失败，说明是latest、best等特殊文件，跳过
                    continue
            
            if not numeric_checkpoints:
                print("未找到有效的数字检查点文件，从头开始训练")
                return False
                
            # 按迭代次数排序，选择最新的
            numeric_checkpoints.sort(key=lambda x: int(x.replace('checkpoint_', '').replace('.pth', '')))
            checkpoint_path = os.path.join(self.checkpoint_dir, numeric_checkpoints[-1])    
            
        
        if os.path.exists(checkpoint_path):
            try:
                checkpoint = torch.load(checkpoint_path, map_location=self.device)
                
                self.actor_critic.load_state_dict(checkpoint['model_state_dict'])
                # self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
                self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])

                
                self.start_iteration = checkpoint['iteration'] + 1
                self.best_reward = checkpoint['best_reward']
                self.episode_rewards = deque(checkpoint['episode_rewards'], maxlen=100)
                self.total_timesteps = checkpoint['total_timesteps']
                
                print(f"成功加载检查点: {checkpoint_path}")
                print(f"从迭代 {self.start_iteration} 继续训练")
                print(f"最佳奖励: {self.best_reward:.2f}")
                print(f"平均奖励: {np.mean(self.episode_rewards) if self.episode_rewards else 0:.2f}")
                
                return True
                
            except Exception as e:
                print(f"加载检查点时出错: {e}")
                return False
        else:
            print(f"检查点文件不存在: {checkpoint_path}")
            return False
    
    def save_checkpoint(self, iteration, is_best=False):
        """保存检查点"""
        checkpoint = {
            'iteration': iteration,
            'model_state_dict': self.actor_critic.state_dict(),
            # 'optimizer_state_dict': self.optimizer.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
            'best_reward': self.best_reward,
            'episode_rewards': list(self.episode_rewards),
            'total_timesteps': self.total_timesteps,
            'hyperparameters': {
                'pi_learning_rate': HP.PI_LEARNING_RATE,
                'v_learning_rate': HP.V_LEARNING_RATE,
                'gamma': HP.GAMMA,
                'clip_epsilon': HP.CLIP_EPSILON,
                'entropy_coef': HP.ENTROPY_COEF,
            }
        }
        
        # 保存常规检查点
        checkpoint_path = os.path.join(self.checkpoint_dir, f'checkpoint_{iteration}.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # 保存最新检查点（覆盖）
        latest_path = os.path.join(self.checkpoint_dir, 'checkpoint_latest.pth')
        torch.save(checkpoint, latest_path)
        
        # 如果是最佳模型，额外保存
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'checkpoint_best.pth')
            torch.save(checkpoint, best_path)
            print(f"保存最佳模型检查点: {best_path}")
        
        print(f"保存检查点: {checkpoint_path}")
        
        # 清理旧的检查点文件（保留最近5个）
        self._cleanup_old_checkpoints()
    
    def _cleanup_old_checkpoints(self):
        """清理旧的检查点文件"""
        checkpoint_files = [f for f in os.listdir(self.checkpoint_dir) 
                        if f.startswith('checkpoint_') and f.endswith('.pth')]
        
        # 过滤出数字迭代次数的文件
        numeric_checkpoints = []
        for f in checkpoint_files:
            try:
                iteration_num = f.replace('checkpoint_', '').replace('.pth', '')
                int(iteration_num)
                numeric_checkpoints.append(f)
            except ValueError:
                # 跳过非数字文件（如latest、best等）
                continue
        
        if len(numeric_checkpoints) > 5:
            # 按迭代次数排序
            numeric_checkpoints.sort(key=lambda x: int(x.replace('checkpoint_', '').replace('.pth', '')))
            # 删除最旧的，保留最新的5个
            for old_file in numeric_checkpoints[:-5]:
                os.remove(os.path.join(self.checkpoint_dir, old_file))
                print(f"删除旧检查点: {old_file}")
    
    def save_training_config(self):
        """保存训练配置"""
        config = {
            'num_robots': HP.NUM_ROBOTS,
            'num_iterations': HP.NUM_ITERATIONS,
            'num_steps': HP.NUM_STEPS,
            'pi_learning_rate': HP.PI_LEARNING_RATE,
            'v_learning_rate': HP.V_LEARNING_RATE,
            'gamma': HP.GAMMA,
            'clip_epsilon': HP.CLIP_EPSILON,
            'entropy_coef': HP.ENTROPY_COEF,
            'ppo_epochs': HP.PPO_EPOCHS,
            'mini_batch_size': HP.MINI_BATCH_SIZE,
            'max_grad_norm': HP.MAX_GRAD_NORM,
            'device': str(self.device),
            'checkpoint_dir': self.checkpoint_dir,
        }
        
        config_path = os.path.join(self.checkpoint_dir, 'training_config.json')
        # 添加目录创建逻辑
        os.makedirs(os.path.dirname(config_path), exist_ok=True)

        with open(config_path, 'w') as f:
            json.dump(config, f, indent=4)
        
        print(f"训练配置已保存: {config_path}")        
     # def update(self, batch):
    #     print("一次update")
    #     # 确保创建新的张量
    #     laser_scans = torch.FloatTensor(batch['laser_scans'].copy()).to(self.device)
    #     goal_positions = torch.FloatTensor(batch['goal_positions'].copy()).to(self.device)
    #     velocities = torch.FloatTensor(batch['velocities'].copy()).to(self.device)
    #     actions = torch.FloatTensor(batch['actions'].copy()).to(self.device)
    #     old_log_probs = torch.FloatTensor(batch['log_probs'].copy()).to(self.device)
    #     advantages = torch.FloatTensor(batch['advantages'].copy()).to(self.device)
    #     returns = torch.FloatTensor(batch['returns'].copy()).to(self.device)
        
    #     # 归一化优势函数
    #     advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
    #     for epoch in range(HP.PPO_EPOCHS):
    #         # 随机打乱数据
    #         indices = torch.randperm(laser_scans.size(0))
            
    #         for start in range(0, laser_scans.size(0), HP.MINI_BATCH_SIZE):
    #             end = start + HP.MINI_BATCH_SIZE
    #             mini_batch_indices = indices[start:end]
                
    #             # 评估当前策略
    #             log_probs, entropy, new_values = self.actor_critic.evaluate_actions(
    #                 laser_scans[mini_batch_indices],
    #                 goal_positions[mini_batch_indices],
    #                 velocities[mini_batch_indices],
    #                 actions[mini_batch_indices]
    #             )
                
    #             # PPO Actor损失
    #             ratio = torch.exp(log_probs - old_log_probs[mini_batch_indices])
    #             surr1 = ratio * advantages[mini_batch_indices]
    #             surr2 = torch.clamp(ratio, 1 - HP.CLIP_EPSILON, 1 + HP.CLIP_EPSILON) * advantages[mini_batch_indices]
    #             policy_loss = -torch.min(surr1, surr2).mean()
                
    #             # 添加熵正则化
    #             entropy_loss = -HP.ENTROPY_COEF * entropy
                
    #             # Critic损失
    #             value_loss = F.mse_loss(new_values, returns[mini_batch_indices])
                
    #             # 总损失
    #             total_loss = policy_loss + entropy_loss + value_loss
                
    #             # 单次反向传播
    #             self.optimizer.zero_grad()
    #             total_loss.backward()
    #             torch.nn.utils.clip_grad_norm_(self.actor_critic.parameters(), HP.MAX_GRAD_NORM)
    #             self.optimizer.step()
                
    #         # 打印训练信息
    #         if epoch % 1 == 0:
    #             print(f"Epoch {epoch}: Policy Loss: {policy_loss.item():.4f}, "
    #                 f"Value Loss: {value_loss.item():.4f}, Entropy: {entropy.item():.4f}")    
    # def save_model(self, filename):
    #     torch.save({
    #         'feature_extractor_state_dict': self.actor_critic.feature_extractor.state_dict(),
    #         'actor_state_dict': self.actor_critic.actor.state_dict(),
    #         'critic_state_dict': self.actor_critic.critic.state_dict(),
    #         'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
    #         'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
    #         'best_reward': self.best_reward
    #     }, filename)
        
    # def load_model(self, filename):
    #     checkpoint = torch.load(filename)
    #     self.actor_critic.feature_extractor.load_state_dict(checkpoint['feature_extractor_state_dict'])
    #     self.actor_critic.actor.load_state_dict(checkpoint['actor_state_dict'])
    #     self.actor_critic.critic.load_state_dict(checkpoint['critic_state_dict'])
    #     self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
    #     self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
    #     self.best_reward = checkpoint['best_reward']