import torch
import sys
import os
import subprocess

def check_gpu():
    print("-" * 50)
    print("GPU Diagnostic Utility")
    print("-" * 50)
    
    # Check Python version
    print(f"Python version: {sys.version}")
    
    # Check PyTorch version
    print(f"PyTorch version: {torch.__version__}")
    
    # Check CUDA availability
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")
    
    if cuda_available:
        print(f"[OK] Device Name: {torch.cuda.get_device_name(0)}")
        print(f"Device Count: {torch.cuda.device_count()}")
        print(f"Current Device: {torch.cuda.current_device()}")
        
        # Memory Info
        t = torch.cuda.get_device_properties(0).total_memory
        r = torch.cuda.memory_reserved(0)
        a = torch.cuda.memory_allocated(0)
        
        print(f"Total Memory: {t / 1024**3:.2f} GB")
        print(f"Reserved Memory: {r / 1024**3:.2f} GB")
        print(f"Allocated Memory: {a / 1024**3:.2f} GB")
    else:
        print("[!] CUDA is NOT available to PyTorch.")
        
        # Check if NVIDIA driver is installed
        try:
            print("\nSearching for NVIDIA hardware...")
            result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
            if result.returncode == 0:
                print("[OK] NVIDIA GPU detected by OS.")
                print("[!] PyTorch cannot see the GPU. You likely have the CPU-only version of PyTorch installed.")
                print(">>> Action: Run 'pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124'")
            else:
                print("[!] No NVIDIA GPU detected by OS or drivers not installed.")
        except FileNotFoundError:
            print("[!] 'nvidia-smi' not found. Is an NVIDIA GPU installed?")

    print("-" * 50)

if __name__ == "__main__":
    check_gpu()
