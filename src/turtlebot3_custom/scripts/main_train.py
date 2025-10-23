#!/usr/bin/env python3
# 不采用
import sys
import os
import rospy
import signal

# 添加src目录到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

# 现在可以导入自定义模块
from networks.actor_critic import ActorNetwork, CriticNetwork
from environment.ros_environment import TurtleBot3MultiRobotEnv
from training.custom_ppo_trainer import CustomPPOTrainer
from utils.verify_environment import verify_cuda_compatibility


def signal_handler(sig, frame):
    """处理Ctrl+C信号"""
    print('\n收到中断信号，正在关闭...')
    sys.exit(0)

def main():
    # 注册信号处理器
    signal.signal(signal.SIGINT, signal_handler)
    
    try:
        # 创建环境
        print("初始化多机器人环境...")
        env = TurtleBot3MultiRobotEnv(num_robots=4, radius=2.0)
        
        # 创建训练器
        print("初始化PPO训练器...")
        trainer = CustomPPOTrainer(
            num_robots=4,
            learning_rate=3e-4,
            gamma=0.99,
            gae_lambda=0.95,
            clip_epsilon=0.2,
            ppo_epochs=10,
            batch_size=64
        )
        
        # 可选：加载预训练模型
        # trainer.load_models("final")
        
        # 开始训练
        trainer.train(
            env=env,
            total_iterations=1000,
            steps_per_iteration=2048
        )
        
    except Exception as e:
        print(f"训练过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        print("程序结束")

if __name__ == "__main__":
    main()