#!/bin/bash
set -e

echo "=== PyTorch Ecosystem Versions ==="
python3 -c "
import sys
print(f'Python: {sys.version}')

try:
    import torch
    print(f'torch: {torch.__version__}')
except ImportError:
    print('torch: not installed')

try:
    import torchvision
    print(f'torchvision: {torchvision.__version__}')
except ImportError:
    print('torchvision: not installed')

try:
    import torchaudio
    print(f'torchaudio: {torchaudio.__version__}')
except ImportError:
    print('torchaudio: not installed')

try:
    import torchcodec
    print(f'torchcodec: {torchcodec.__version__}')
except ImportError:
    print('torchcodec: not installed')
"
echo "=================================="
echo ""

# Execute the main command
exec "$@"