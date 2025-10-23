import os
import csv
import json
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from datetime import datetime
from collections import deque

class TrainingLogger:
    def __init__(self, log_dir="training_logs"):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        
        # 创建数据文件
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.episodes_file = os.path.join(self.log_dir, f"episodes_{timestamp}.csv")
        self.training_file = os.path.join(self.log_dir, f"training_{timestamp}.csv")
        
        # 初始化CSV文件头
        self._init_episodes_file()
        self._init_training_file()
        
        # 用于计算移动平均的缓冲区
        self.recent_rewards = deque(maxlen=100)
        self.recent_successes = deque(maxlen=100)
        self.recent_times = deque(maxlen=100)
        
        # 累计统计
        self.total_episodes = 0
        self.successful_episodes = 0
        
    def _init_episodes_file(self):
        """初始化episode数据文件头"""
        with open(self.episodes_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'episode', 'reward', 'time', 'success', 
                'path_length', 'success_rate', 'timestamp'
            ])
    
    def _init_training_file(self):
        """初始化训练统计文件头"""
        with open(self.training_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'iteration', 'avg_reward', 'avg_time', 'success_rate',
                'total_timesteps', 'timestamp'
            ])
    
    def log_episode(self, episode, reward, time, success, path_length):
        """记录单个episode的数据"""
        self.total_episodes += 1
        if success:
            self.successful_episodes += 1
            
        success_rate = self.successful_episodes / self.total_episodes
        
        # 更新移动平均缓冲区
        self.recent_rewards.append(reward)
        self.recent_successes.append(success)
        self.recent_times.append(time)
        
        # 写入文件
        with open(self.episodes_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                episode, reward, time, success, 
                path_length, success_rate, datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            ])
        
        # 打印episode信息
        success_status = "成功" if success else "失败"
        print(f"Episode {episode:4d} | 奖励: {reward:8.2f} | 时间: {time:6.2f}s | "
              f"状态: {success_status} | 路径长度: {path_length:5.1f} | 成功率: {success_rate:.3f}")
    
    def log_training_iteration(self, iteration, total_timesteps):
        """记录训练迭代的统计信息"""
        if len(self.recent_rewards) == 0:
            return
            
        avg_reward = np.mean(self.recent_rewards)
        avg_time = np.mean(self.recent_times)
        success_rate = np.mean(self.recent_successes)
        
        with open(self.training_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                iteration, avg_reward, avg_time, success_rate,
                total_timesteps, datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            ])
    
    def generate_plots(self):
        """生成训练过程图表"""
        try:
            # 读取episode数据
            df_episodes = pd.read_csv(self.episodes_file)
            if len(df_episodes) == 0:
                print("没有episode数据可绘制图表")
                return
            
            episodes = df_episodes['episode'].values
            rewards = df_episodes['reward'].values
            success_rates = df_episodes['success_rate'].values
            times = df_episodes['time'].values
            
            # 创建图表
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 1. 奖励曲线
            ax1.plot(episodes, rewards, 'b-', alpha=0.6, linewidth=1)
            if len(episodes) > 10:
                window = min(50, len(episodes) // 2)
                rewards_ma = pd.Series(rewards).rolling(window=window, center=True).mean()
                ax1.plot(episodes, rewards_ma, 'r-', linewidth=2, label=f'{window} episode MA')
                ax1.legend()
            ax1.set_xlabel('Episode')
            ax1.set_ylabel('Reward')
            ax1.set_title('Training Rewards')
            ax1.grid(True, alpha=0.3)
            
            # 2. 成功率曲线
            ax2.plot(episodes, success_rates, 'g-', linewidth=2)
            ax2.set_xlabel('Episode')
            ax2.set_ylabel('Success Rate')
            ax2.set_title('Success Rate Over Time')
            ax2.set_ylim(0, 1)
            ax2.grid(True, alpha=0.3)
            
            # 3. 时间曲线
            ax3.plot(episodes, times, 'orange', alpha=0.6, linewidth=1)
            if len(episodes) > 10:
                times_ma = pd.Series(times).rolling(window=window, center=True).mean()
                ax3.plot(episodes, times_ma, 'r-', linewidth=2, label=f'{window} episode MA')
                ax3.legend()
            ax3.set_xlabel('Episode')
            ax3.set_ylabel('Time (s)')
            ax3.set_title('Episode Duration')
            ax3.grid(True, alpha=0.3)
            
            # 4. 路径长度曲线（仅成功案例）
            successful_data = df_episodes[df_episodes['success'] == True]
            if len(successful_data) > 0:
                ax4.plot(successful_data['episode'], successful_data['path_length'], 
                        'purple', alpha=0.6, linewidth=1)
                if len(successful_data) > 10:
                    path_ma = pd.Series(successful_data['path_length']).rolling(
                        window=min(20, len(successful_data)//2), center=True).mean()
                    ax4.plot(successful_data['episode'], path_ma, 'r-', linewidth=2, label='Moving Average')
                    ax4.legend()
                ax4.set_xlabel('Episode')
                ax4.set_ylabel('Path Length')
                ax4.set_title('Path Length (Successful Episodes Only)')
                ax4.grid(True, alpha=0.3)
            else:
                ax4.text(0.5, 0.5, 'No successful episodes', ha='center', va='center', transform=ax4.transAxes)
                ax4.set_title('Path Length - No Data')
            
            plt.tight_layout()
            plot_path = os.path.join(self.log_dir, "training_plots.png")
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"训练图表已保存: {plot_path}")
            
        except Exception as e:
            print(f"生成图表时出错: {e}")
    
    def print_final_statistics(self):
        """打印最终训练统计"""
        try:
            df_episodes = pd.read_csv(self.episodes_file)
            if len(df_episodes) == 0:
                print("没有训练统计数据")
                return
                
            total_episodes = len(df_episodes)
            successful_episodes = len(df_episodes[df_episodes['success'] == True])
            overall_success_rate = successful_episodes / total_episodes
            
            # 计算成功案例的平均路径长度
            successful_data = df_episodes[df_episodes['success'] == True]
            avg_path_length = successful_data['path_length'].mean() if len(successful_data) > 0 else 0
            
            # 平均统计
            avg_reward = df_episodes['reward'].mean()
            avg_time = df_episodes['time'].mean()
            
            print("\n" + "="*60)
            print("训练最终统计")
            print("="*60)
            print(f"总episodes数: {total_episodes}")
            print(f"成功episodes数: {successful_episodes}")
            print(f"总体成功率 (SR): {overall_success_rate:.3f} ({overall_success_rate*100:.1f}%)")
            print(f"平均路径长度 (APL): {avg_path_length:.2f} steps")
            print(f"平均奖励: {avg_reward:.2f}")
            print(f"平均时间: {avg_time:.2f} seconds")
            print("="*60)
            
            # 保存最终统计到文件
            stats_file = os.path.join(self.log_dir, "training_statistics.txt")
            with open(stats_file, 'w') as f:
                f.write("Training Statistics\n")
                f.write("="*40 + "\n")
                f.write(f"Total Episodes: {total_episodes}\n")
                f.write(f"Successful Episodes: {successful_episodes}\n")
                f.write(f"Overall Success Rate (SR): {overall_success_rate:.3f}\n")
                f.write(f"Average Path Length (APL): {avg_path_length:.2f}\n")
                f.write(f"Average Reward: {avg_reward:.2f}\n")
                f.write(f"Average Time: {avg_time:.2f}\n")
            
            print(f"训练统计已保存: {stats_file}")
            
        except Exception as e:
            print(f"计算最终统计时出错: {e}")