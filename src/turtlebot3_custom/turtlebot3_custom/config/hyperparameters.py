class Hyperparameters:
    # PPO 超参数
    PI_LEARNING_RATE = 3e-4      # 稍微提高学习率
    V_LEARNING_RATE = 1e-3
    GAMMA = 0.99
    LAMBDA = 0.95
    CLIP_EPSILON = 0.2
    VALUE_COEF = 0.5
    ENTROPY_COEF = 0.01
    MAX_GRAD_NORM = 0.5
    
    # 训练参数
    NUM_ROBOTS = 4
    NUM_ENVS = 4
    NUM_STEPS = 1024          # 减少步数，因为TurtleBot3移动较慢
    MINI_BATCH_SIZE = 64
    PPO_EPOCHS = 4            # 减少PPO迭代次数
    NUM_ITERATIONS = 1000
    
    # 网络参数 - 调整以适应360维激光数据
    HIDDEN_SIZE = 512         # 增加隐藏层大小
    LASER_HISTORY = 1         # 减少历史帧数，因为360维数据已经很丰富
    
    # 奖励参数 - 调整以鼓励更平滑的运动
    ARRIVAL_REWARD = 15.0
    COLLISION_PENALTY = -50.0
    PROGRESS_WEIGHT = 2.5
    ROTATION_PENALTY = -1.0 #ROTATION_PENALTY = -0.1
    TIME_PENALTY = -0.01      # 新增时间惩罚
    SMOOTHNESS_REWARD = 0.03   # 新增平滑运动奖励
    PROGRESS_COEFFICIENT = 0.5 # 进度奖励系数
    OUT_OF_BOUND_PENALTY = -50.0  # 超出边界的惩罚
    ORIENTATION_COEFFICIENT = 0.01 #角度进度系数
    
    # 环境参数
    MAX_STEPS = 1000          # 增加最大步数，因为速度较慢
    SUCCESS_DISTANCE = 0.3    # 增加成功距离，更实际
    ROBOT_RADIUS = 0.12       # TurtleBot3 Waffle Pi的实际半径
    # 世界边界参数
    WORLD_X_MIN = -5.0  # 世界x轴最小边界
    WORLD_X_MAX = 5.0   # 世界x轴最大边界
    WORLD_Y_MIN = -5.0  # 世界y轴最小边界
    WORLD_Y_MAX = 5.0   # 世界y轴最大边界
    
    MAX_ANGULAE_VEL = 1.82
    MAX_LINEAR_VEL = 0.26
    # 新增训练参数
    BATCH_SIZE = 64
    TIME_STEP = 0.1           # 控制时间步长