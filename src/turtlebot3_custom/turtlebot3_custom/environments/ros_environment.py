#!/usr/bin/env python3
# 不采用
import rospy
import numpy as np
import math
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from tf.transformations import euler_from_quaternion

class TurtleBot3MultiRobotEnv:
    """多机器人ROS环境接口"""
    
    def __init__(self, num_robots=4, radius=2.0):
        self.num_robots = num_robots
        self.radius = radius
        
        # 初始化ROS节点
        if not rospy.get_node_uri():
            rospy.init_node('turtlebot3_custom_env', anonymous=True)
        
        # 机器人状态存储
        self.robot_positions = np.zeros((num_robots, 3))  # [x, y, theta]
        self.lidar_data = np.zeros((num_robots, 360))
        self.target_positions = self._generate_target_positions()
        
        # ROS发布器和订阅器
        self.cmd_publishers = []
        self.odom_subscribers = []
        self.lidar_subscribers = []
        
        self._setup_ros_communication()
        
        # 等待所有话题连接
        rospy.sleep(2.0)
        
        print(f"初始化了 {num_robots} 个机器人的环境")
    
    def _generate_target_positions(self):
        """生成目标位置（顺时针交换）"""
        targets = []
        angle_step = 2 * math.pi / self.num_robots
        
        for i in range(self.num_robots):
            # 顺时针交换：机器人i的目标是机器人(i+1)%N的位置
            target_idx = (i + 1) % self.num_robots
            angle = target_idx * angle_step
            x = self.radius * math.cos(angle)
            y = self.radius * math.sin(angle)
            targets.append([x, y])
        
        return np.array(targets)
    
    def _setup_ros_communication(self):
        """设置ROS通信"""
        for i in range(self.num_robots):
            # 命令发布器
            cmd_pub = rospy.Publisher(f'/tb3_{i}/cmd_vel', Twist, queue_size=10)
            self.cmd_publishers.append(cmd_pub)
            
            # 里程计订阅器
            odom_sub = rospy.Subscriber(
                f'/tb3_{i}/odom',
                Odometry,
                self._odom_callback,
                callback_args=i
            )
            self.odom_subscribers.append(odom_sub)
            
            # 激光雷达订阅器
            lidar_sub = rospy.Subscriber(
                f'/tb3_{i}/scan',
                LaserScan,
                self._lidar_callback,
                callback_args=i
            )
            self.lidar_subscribers.append(lidar_sub)
    
    def _odom_callback(self, msg, robot_id):
        """里程计回调函数"""
        pose = msg.pose.pose
        position = pose.position
        orientation = pose.orientation
        
        # 转换为欧拉角
        orientation_list = [orientation.x, orientation.y, orientation.z, orientation.w]
        _, _, yaw = euler_from_quaternion(orientation_list)
        
        self.robot_positions[robot_id] = [position.x, position.y, yaw]
    
    def _lidar_callback(self, msg, robot_id):
        """激光雷达回调函数"""
        ranges = np.array(msg.ranges)
        
        # 处理无效值
        ranges = np.nan_to_num(ranges, nan=msg.range_max, posinf=msg.range_max, neginf=0.0)
        
        # 确保数据长度一致
        if len(ranges) > 360:
            ranges = ranges[:360]
        elif len(ranges) < 360:
            ranges = np.pad(ranges, (0, 360 - len(ranges)), 'constant', constant_values=msg.range_max)
        
        self.lidar_data[robot_id] = ranges
    
    def get_observations(self):
        """获取当前观测"""
        # 激光雷达数据 [num_robots, 360]
        lidar_obs = self.lidar_data.copy()
        
        # 目标相对信息 [num_robots, 3] - [dx, dy, distance]
        target_info = []
        for i in range(self.num_robots):
            x, y, theta = self.robot_positions[i]
            target_x, target_y = self.target_positions[i]
            
            dx = target_x - x
            dy = target_y - y
            distance = math.sqrt(dx**2 + dy**2)
            
            target_info.append([dx, dy, distance])
        
        target_info = np.array(target_info)
        
        return lidar_obs, target_info
    
    def execute_actions(self, actions):
        """
        执行动作
        actions: [num_robots, 2] - 每个机器人的[线速度, 角速度]
        """
        for i in range(self.num_robots):
            twist = Twist()
            twist.linear.x = float(actions[i, 0])
            twist.angular.z = float(actions[i, 1])
            self.cmd_publishers[i].publish(twist)
    
    def compute_reward(self):
        """计算奖励函数"""
        total_reward = 0.0
        
        for i in range(self.num_robots):
            x, y, _ = self.robot_positions[i]
            target_x, target_y = self.target_positions[i]
            
            # 到目标的距离
            distance = math.sqrt((x - target_x)**2 + (y - target_y)**2)
            
            # 距离奖励（负奖励）
            distance_reward = -distance * 0.5
            
            # 到达目标奖励
            if distance < 0.15:  # 到达阈值
                distance_reward += 50.0
            
            # 朝向目标奖励
            target_angle = math.atan2(target_y - y, target_x - x)
            current_angle = self.robot_positions[i, 2]
            angle_diff = abs(self._normalize_angle(target_angle - current_angle))
            orientation_reward = (math.pi - angle_diff) / math.pi * 0.5
            
            total_reward += distance_reward + orientation_reward
        
        # 碰撞惩罚
        collision_penalty = self._check_collisions() * 20.0
        total_reward -= collision_penalty
        
        # 效率奖励（鼓励快速完成）
        total_reward -= 0.1  # 每步小惩罚
        
        return total_reward
    
    def _check_collisions(self):
        """检查碰撞"""
        collisions = 0
        
        # 机器人间碰撞
        for i in range(self.num_robots):
            for j in range(i + 1, self.num_robots):
                pos_i = self.robot_positions[i, :2]
                pos_j = self.robot_positions[j, :2]
                distance = np.linalg.norm(pos_i - pos_j)
                
                if distance < 0.25:  # 碰撞阈值
                    collisions += 1
            
            # 与障碍物碰撞（通过激光雷达）
            if np.min(self.lidar_data[i]) < 0.15:
                collisions += 1
        
        return collisions
    
    def is_done(self):
        """检查是否完成"""
        all_at_target = True
        
        for i in range(self.num_robots):
            x, y, _ = self.robot_positions[i]
            target_x, target_y = self.target_positions[i]
            distance = math.sqrt((x - target_x)**2 + (y - target_y)**2)
            
            if distance > 0.15:  # 完成阈值
                all_at_target = False
                break
        
        return all_at_target
    
    def reset(self):
        """重置环境（在Gazebo中需要特殊处理）"""
        # 停止所有机器人
        for i in range(self.num_robots):
            twist = Twist()
            self.cmd_publishers[i].publish(twist)
        
        rospy.sleep(1.0)
        
        # 注意：在Gazebo中完全重置需要更复杂的操作
        # 这里只是停止机器人，实际位置可能不会重置
        print("环境已重置（机器人已停止）")
    
    def _normalize_angle(self, angle):
        """标准化角度到 [-pi, pi]"""
        while angle > math.pi:
            angle -= 2 * math.pi
        while angle < -math.pi:
            angle += 2 * math.pi
        return angle
    
    def get_episode_info(self):
        """获取回合信息"""
        success_count = 0
        avg_distance = 0.0
        
        for i in range(self.num_robots):
            x, y, _ = self.robot_positions[i]
            target_x, target_y = self.target_positions[i]
            distance = math.sqrt((x - target_x)**2 + (y - target_y)**2)
            
            avg_distance += distance
            if distance < 0.15:
                success_count += 1
        
        avg_distance /= self.num_robots
        success_rate = success_count / self.num_robots
        
        return {
            'success_rate': success_rate,
            'avg_distance_to_target': avg_distance,
            'collisions': self._check_collisions()
        }