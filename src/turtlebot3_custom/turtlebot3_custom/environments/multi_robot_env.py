#!/usr/bin/env python3
import rospy
import numpy as np
import math
from geometry_msgs.msg import Twist, Point
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from std_srvs.srv import Empty
from tf.transformations import euler_from_quaternion
from turtlebot3_custom.config.hyperparameters import Hyperparameters as HP
from turtlebot3_custom.config.network_params import NetworkParams as NP

class TurtleBot3Robot:
    def __init__(self, robot_name, initial_position, goal_position):
        self.name = robot_name
        self.initial_position = initial_position
        self.goal_position = goal_position
        self.goal_orientation = 0.0
        
        # ROS 发布器和订阅器
        self.cmd_vel_pub = rospy.Publisher(f'/{robot_name}/cmd_vel', Twist, queue_size=10)
        self.laser_sub = rospy.Subscriber(f'/{robot_name}/scan', LaserScan, self.laser_callback)
        self.odom_sub = rospy.Subscriber(f'/{robot_name}/odom', Odometry, self.odom_callback)
        
        # 状态变量
        self.position = np.array([0.0, 0.0])
        self.orientation = 0.0
        self.linear_vel = 0.0
        self.angular_vel = 0.0
        self.laser_data = np.ones(NP.LASER_RAYS) * NP.LASER_MAX_RANGE
        
        self.laser_history = np.ones((HP.LASER_HISTORY, NP.LASER_RAYS)) * NP.LASER_MAX_RANGE
        
    def laser_callback(self, data):
        # 处理激光数据
        ranges = np.array(data.ranges)
        ranges = np.nan_to_num(ranges, nan=NP.LASER_MAX_RANGE)
        ranges = np.clip(ranges, 0, NP.LASER_MAX_RANGE)
        
        # 更新历史数据
        self.laser_history = np.roll(self.laser_history, 1, axis=0)
        self.laser_history[0] = ranges
        
    def odom_callback(self, data):
        # 处理里程计数据
        self.position[0] = data.pose.pose.position.x
        self.position[1] = data.pose.pose.position.y
        
        orientation_q = data.pose.pose.orientation
        orientation_list = [orientation_q.x, orientation_q.y, orientation_q.z, orientation_q.w]
        _, _, yaw = euler_from_quaternion(orientation_list)
        self.orientation = yaw
        
        self.linear_vel = data.twist.twist.linear.x
        self.angular_vel = data.twist.twist.angular.z
        
    def get_observation(self):
        # 获取相对目标位置（极坐标）
        relative_goal = self.goal_position - self.position
        goal_distance = np.linalg.norm(relative_goal)
        goal_angle = math.atan2(relative_goal[1], relative_goal[0]) - self.orientation
        goal_angle = math.atan2(math.sin(goal_angle), math.cos(goal_angle))  # 归一化到 [-pi, pi]
        
        goal_observation = np.array([goal_distance, goal_angle])
        velocity_observation = np.array([self.linear_vel, self.angular_vel])
        
        return self.laser_history.flatten(), goal_observation, velocity_observation
        
    def apply_action(self, action):
        cmd_vel = Twist()

        # print(action.shape)

        cmd_vel.linear.x = float(action[0])
        cmd_vel.angular.z = float(action[1])
        self.cmd_vel_pub.publish(cmd_vel)
        
    def reset(self):
        # 重置机器人位置（通过Gazebo服务）
        reset_proxy = rospy.ServiceProxy('/gazebo/reset_world', Empty)
        try:
            reset_proxy()
        except rospy.ServiceException as e:
            rospy.logwarn(f"Reset failed: {e}")

class MultiRobotEnv:
    def __init__(self):
        # rospy.init_node('multi_robot_env', anonymous=True)
        
        # 圆周参数
        self.circle_radius = 3.0
        
        # 初始化机器人
        self.robots = []
        self.initialize_robots()
        
        self.step_count = 0
        # 存储每个机器人的上一步距离，用于计算进度奖励
        self.previous_distances = [self.circle_radius * 2] * len(self.robots)  # 初始化为最大可能距离
        self.previous_orientation = [0, math.pi/2, math.pi, 3*math.pi/2]
        
    def initialize_robots(self):
        # 4个机器人均匀分布在圆周上
        angles = [0, math.pi/2, math.pi, 3*math.pi/2]
        
        for i, angle in enumerate(angles):
            robot_name = f"robot_{i+1}"
            
            # 初始位置
            start_x = self.circle_radius * math.cos(angle)
            start_y = self.circle_radius * math.sin(angle)
            start_pos = np.array([start_x, start_y])
            
            # 目标位置（对面位置）
            goal_angle = angle + math.pi
            goal_x = self.circle_radius * math.cos(goal_angle)
            goal_y = self.circle_radius * math.sin(goal_angle)
            goal_pos = np.array([goal_x, goal_y])
            
            robot = TurtleBot3Robot(robot_name, start_pos, goal_pos)
            robot.goal_orientation = angle
            self.robots.append(robot)
            
    def step(self, actions):
        rewards = []
        dones = []
        observations = []
        infos = []
        # 应用动作
        for i, robot in enumerate(self.robots):
            robot.apply_action(actions[i])
            
        # 等待动作执行
        rospy.sleep(0.1)  # 对应10Hz控制频率
        
        # 获取观测和奖励
        for i, robot in enumerate(self.robots):
            obs = robot.get_observation()
            reward, done, info = self.compute_reward(robot, actions[i], i)
            done = info.get('success',False)
            
            observations.append(obs)
            rewards.append(reward)
            dones.append(done)
            infos.append(info)
            # print(info)
        self.step_count += 1
        # 检查是否有机器人超出边界，如果有则重置环境
        # if self.check_any_robot_out_of_bound():
        #     print("有机器人超出世界边界，重置环境")
            # observations = self.reset()
            # # 设置所有机器人的done为True，表示episode结束
            # dones = [False] * len(self.robots)
            # # 重置步数计数
            # self.step_count = 0
        
        return observations, rewards, dones, infos
        
    def compute_reward(self, robot, action, robot_index):
        # 计算到目标的距离
        current_distance = np.linalg.norm(robot.goal_position - robot.position)
        current_orientation = robot.orientation - robot.goal_orientation
        # 获取上一步的距离
        previous_distance = self.previous_distances[robot_index]
        previous_orientation = self.previous_orientation[robot_index] - robot.goal_orientation
        # 更新距离记录
        self.previous_distances[robot_index] = current_distance

        # 进度奖励
        progress_reward = 10 * HP.PROGRESS_COEFFICIENT * (previous_distance - current_distance) 

        # progress_reward = HP.PROGRESS_COEFFICIENT * (previous_distance - current_distance) / (HP.MAX_LINEAR_VEL * 0.1)
        # 旋转惩罚
        rotation_penalty = HP.ROTATION_PENALTY * abs(action[1]) / HP.MAX_ANGULAE_VEL

        # relative_goal = robot.goal_position - robot.position
        # goal_angle = math.atan2(relative_goal[1], relative_goal[0]) - robot.orientation
        # goal_angle = math.atan2(math.sin(goal_angle), math.cos(goal_angle))
        # goal_alignment_reward = HP.GOAL_ALIGNMENT_COEFFICIENT * (1 - abs(goal_angle) / math.pi)

        orientation_penalty = HP.ORIENTATION_COEFFICIENT * (previous_orientation-current_orientation)/(HP.MAX_ANGULAE_VEL*0.1)
        smoothness_reward = 0
        # smoothness_reward = - HP.SMOOTHNESS_REWARD * (abs(action[0] - robot.linear_vel)/HP.MAX_LINEAR_VEL + abs(action[1] - robot.angular_vel)/HP.MAX_ANGULAE_VEL)
        total_reward = progress_reward + rotation_penalty + orientation_penalty + smoothness_reward
            
        # 碰撞检测
        if self.check_collision(robot):
            info = {'success': False, 'collision': True, 'out_of_bound': False,'time_error': False}
            print(f"robot_{robot_index+1} 发生碰撞")
            return total_reward + HP.COLLISION_PENALTY, True, info
        if self.check_out_of_bound(robot):
            print(f"robot_{robot_index+1} 越界")
            info = {'success': False, 'collision': False, 'out_of_bound': True,'time_error': False}    
            return total_reward + HP.OUT_OF_BOUND_PENALTY, True, info
        # 步数限制
        if self.step_count >= HP.MAX_STEPS:
            # print("超时")
            info = {'success': False, 'collision': True, 'out_of_bound': False,'time_error': True}
            return total_reward, False, info
        # 到达目标奖励
        if current_distance < HP.SUCCESS_DISTANCE:
            info = {'success': True, 'collision': False, 'out_of_bound': False, 'time_error': False}
            return total_reward + HP.ARRIVAL_REWARD, True, info
        info = {'success': False, 'collision': False, 'out_of_bound': False,'time_error': False}
        return total_reward, False, info
        
    def check_collision(self, robot):
        # 检查与障碍物或其他机器人的碰撞
        min_laser_distance = np.min(robot.laser_history[0])
        
        if min_laser_distance < HP.ROBOT_RADIUS + 0.05:
            return True
            
        # 检查与其他机器人的碰撞
        for other_robot in self.robots:
            if other_robot is not robot:
                distance = np.linalg.norm(robot.position - other_robot.position)
                if distance < 2 * HP.ROBOT_RADIUS + 0.1:
                    return True
                    
        return False
    def check_out_of_bound(self, robot):
        """检查单个机器人是否超出世界边界"""
        x, y = robot.position
        if (x < HP.WORLD_X_MIN or x > HP.WORLD_X_MAX or 
            y < HP.WORLD_Y_MIN or y > HP.WORLD_Y_MAX):
            return True
        return False
    
    def check_any_robot_out_of_bound(self):
        """检查是否有任何机器人超出世界边界"""
        for robot in self.robots:
            if self.check_out_of_bound(robot):
                return True
        return False    
    def reset(self):
        self.step_count = 0
        
        # 重置所有机器人
        for robot in self.robots:
            robot.reset()
            
        # 等待重置完成
        rospy.sleep(1.0)
        
        # 获取初始观测
        observations = []
        for robot in self.robots:
            obs = robot.get_observation()
            observations.append(obs)
            
        return observations
        
    def get_observation_space(self):
        laser_dim = NP.LASER_RAYS * HP.LASER_HISTORY
        goal_dim = NP.GOAL_DIM
        velocity_dim = NP.VELOCITY_DIM
        return (laser_dim + goal_dim + velocity_dim,)
        
    def get_action_space(self):
        return 2  # 线速度和角速度