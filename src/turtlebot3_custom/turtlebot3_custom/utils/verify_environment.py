import torch
import sys

def verify_cuda_compatibility():
    """验证CUDA兼容性"""
    print("=" * 50)
    print("环境验证")
    print("=" * 50)
    
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"设备名称: {torch.cuda.get_device_name(0)}")
        
        # 测试计算
        x = torch.randn(3, 3).cuda()
        y = torch.randn(3, 3).cuda()
        z = torch.matmul(x, y)
        print("✅ CUDA计算测试通过")
    
    print(f"Python版本: {sys.version}")