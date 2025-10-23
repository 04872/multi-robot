class NetworkParams:
    # 激光雷达参数
    LASER_RAYS = 360
    LASER_MAX_RANGE = 3.5
    LASER_ANGLE = 360  # 度
    
    # 动作空间
    LINEAR_VEL_RANGE = (0.0, 0.26)  # m/s
    ANGULAR_VEL_RANGE = (-1.82, 1.82)  # rad/s
    
    # 观测空间维度
    GOAL_DIM = 2  # 极坐标 (距离, 角度)
    VELOCITY_DIM = 2  # (线速度, 角速度)

    COLLISION_DISTANCE = 0.15  # 碰撞距离，考虑机器人半径
    GOAL_THRESHOLD = 0.3       # 目标到达阈值，比SUCCESS_DISTANCE稍大