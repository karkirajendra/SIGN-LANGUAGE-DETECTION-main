"""Sign language detection package."""

import os

# Hide TensorFlow startup noise: CPU feature notes, and CUDA/cuDNN/cuBLAS plugin registration
# messages that appear on machines without a GPU. Python exceptions are still raised.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
