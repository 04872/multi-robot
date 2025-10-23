#!/usr/bin/env python3
import rospy
import torch
import numpy as np
import sys
import os
from tensorboardX import SummaryWriter
from datetime import datetime
from geometry_msgs.msg import Twist

from turtlebot3_custom.environments.multi_robot_env import MultiRobotEnv
from turtlebot3_custom.training.ppo_trainer import PPOTrainer
from turtlebot3_custom.config.hyperparameters import Hyperparameters as HP

def main():
    # 创建 Tensorboard 写入器
    # log_dir = f"runs/ppo_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    # writer = SummaryWriter(log_dir=log_dir)

    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)

    torch.autograd.set_detect_anomaly(True)
    # 检查点目录
    checkpoint_dir = "training_checkpoints"
    print("=== TurtleBot3 多机器人PPO训练 ===")
    print(f"机器人数量: {HP.NUM_ROBOTS}")
    print(f"训练迭代次数: {HP.NUM_ITERATIONS}")
    print(f"设备: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print(f"检查点目录：{checkpoint_dir}")
    
    try:
        # 初始化ROS节点
        rospy.init_node('turtlebot3_ppo_trainer', anonymous=True)
        
        # 等待Gazebo启动
        rospy.loginfo("等待Gazebo服务启动...")
        rospy.wait_for_service('/gazebo/reset_world')
        rospy.loginfo("Gazebo服务已就绪")
        
        # 初始化环境
        rospy.loginfo("初始化多机器人环境...")
        env = MultiRobotEnv()
        
        # 初始化训练器
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        # trainer = PPOTrainer(env, device, writer)
        trainer = PPOTrainer(env, checkpoint_dir, device)

        # print("记录计算图...")
        # record_computation_graph(trainer, writer)
        rospy.loginfo("开始PPO训练...")
        
        # 开始训练
        trainer.train(HP.NUM_ITERATIONS)
        
        rospy.loginfo("训练完成!")
        
    except rospy.ROSInterruptException:
        rospy.logwarn("训练被ROS中断")
    except KeyboardInterrupt:
        rospy.loginfo("训练被用户中断")
    except Exception as e:
        rospy.logerr(f"训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 关闭写入器
        # writer.close()

        # env.shutdown()

        # 保存最终模型
        try:
            trainer.save_model("final_model.pth")
            rospy.loginfo("最终模型已保存")
        except:
            rospy.logwarn("保存最终模型失败")
        
        # 停止所有机器人的运动
        rospy.loginfo("停止所有机器人...")
        try:
            for robot in env.robots:
                cmd_vel = Twist()
                cmd_vel.linear.x = 0.0
                cmd_vel.angular.z = 0.0
                robot.cmd_vel_pub.publish(cmd_vel)
        except:
            pass
def record_computation_graph(trainer, writer):
    """记录 ActorCritic 网络的计算图"""
    try:
        # 创建示例输入
        batch_size = 4  # 示例批量大小
        laser_scan = torch.randn(batch_size, 360).to(trainer.device)
        goal_position = torch.randn(batch_size, 2).to(trainer.device)
        current_velocity = torch.randn(batch_size, 2).to(trainer.device)
        actions = torch.randn(batch_size, 2).to(trainer.device)
        
        # 设置为训练模式以记录完整的计算图
        trainer.actor_critic.train()
        
        print("记录 Actor 网络计算图...")
        # 记录 Actor 网络
        writer.add_graph(trainer.actor_critic.actor, 
                        (laser_scan, goal_position, current_velocity))
        
        print("记录 Critic 网络计算图...")
        # 记录 Critic 网络
        writer.add_graph(trainer.actor_critic.critic,
                        (laser_scan, goal_position, current_velocity))
        
        print("记录特征提取器计算图...")
        # 记录特征提取器
        writer.add_graph(trainer.actor_critic.feature_extractor,
                        (laser_scan, goal_position, current_velocity))
        
        print("记录完整的 evaluate_actions 计算图...")
        # 记录完整的 evaluate_actions 方法
        writer.add_graph(trainer.actor_critic,
                        (laser_scan, goal_position, current_velocity, actions))
        
        # 切换回评估模式
        trainer.actor_critic.eval()
        
        print("计算图记录完成！")
        
    except Exception as e:
        print(f"记录计算图时出错: {e}")
        import traceback
        traceback.print_exc()
if __name__ == "__main__":
    main()