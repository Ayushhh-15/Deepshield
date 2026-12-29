import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA runtime:", torch.version.cuda)
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"VRAM: {total:.1f} GB")
    x = torch.randn(2000, 2000, device="cuda")
    y = x @ x
    torch.cuda.synchronize()
    print("GPU matrix multiply OK:", y.shape)
else:
    print("GPU NOT detected. Do not continue; send me this output.")