"""Print the library versions and check that PyTorch can use the GPU.

Run:  .venv\\Scripts\\python scripts\\check_env.py
"""
import sys

import numpy
import open_clip
import sklearn
import torch
import torchvision

print("python      ", sys.version.split()[0])
print("torch       ", torch.__version__)
print("torchvision ", torchvision.__version__)
print("open_clip   ", open_clip.__version__)
print("numpy       ", numpy.__version__)
print("scikit-learn", sklearn.__version__)
print("CUDA build  ", torch.version.cuda)
print("GPU visible ", torch.cuda.is_available())
if torch.cuda.is_available():
    gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print("GPU         ", torch.cuda.get_device_name(0), f"({gb:.1f} GB)")
else:
    print("No GPU found. Feature extraction needs the CUDA build of torch (see README).")
    sys.exit(1)
