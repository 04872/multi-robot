#!/bin/bash
# 不采用
# 设置环境变量
source /opt/ros/noetic/setup.bash
source ~/turtlebot3_custom_ws/devel/setup.bash
export TURTLEBOT3_MODEL=waffle_pi

# 启动Gazebo仿真
echo "启动Gazebo仿真..."
roslaunch turtlebot3_custom multi_robot_swap.launch &

# 等待Gazebo启动
sleep 15

# 启动训练
echo "开始PPO训练..."
python3 main_train.py

# 关闭所有进程
echo "训练完成，关闭所有进程..."
killall gzserver
killall gzclient
rosnode kill -a