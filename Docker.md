https://github.com/NVIDIA/gpu-driver-container/tree/main
https://catalog.ngc.nvidia.com/orgs/nvidia/containers/driver/tags?version=580.126.16-ubuntu24.04

## NVIDIA GPU Architecture → CUDA Compute Capability Mapping

| Architecture               | Compute Capability | Min CUDA         | Example GPUs                                          |
| -------------------------- | ------------------ | ---------------- | ----------------------------------------------------- |
| **Volta**                  | SM 7.0/7.2         | CUDA 9+          | V100, Titan V, Jetson AGX Xavier                      |
| **Turing**                 | SM 7.5             | CUDA 10+         | RTX 2080, RTX 2060, Tesla T4, Titan RTX               |
| **Ampere**                 | SM 8.0/8.6/8.7     | CUDA 11.1+       | A100 (SM80), RTX 3090/3080 (SM86), Jetson Orin (SM87) |
| **Ada Lovelace**           | SM 8.9             | CUDA 11.8+       | RTX 4090/4080, L40, L4, RTX 6000 Ada                  |
| **Hopper**                 | SM 9.0/9.0a        | CUDA 12+         | H100, H200                                            |
| **Blackwell**              | SM 10.0/10.0a/10.3 | CUDA 12.6+/12.8+ | B100, B200, GB200, B300, GB300                        |
| **Blackwell (Consumer)**   | SM 12.0            | CUDA 12.8+       | RTX 5090/5080/5070/5060, RTX PRO Blackwell series     |
| **GB10 (Grace Blackwell)** | **SM 12.1**        | **CUDA 13.0+**   | **DGX Spark**                                         |
| **Jetson Thor**            | SM 11.0            | CUDA 13.0+       | Jetson AGX Thor, DRIVE AGX Thor                       |

---

docker compose up -d && docker compose exec ltx /bin/bash

python -m ltx_pipelines.ti2vid_one_stage  \
    --checkpoint-path ../../models/models/ltx-2-19b-distilled-fp8.safetensors  \
    --gemma-root ../../models/gemma-3-12b-it  \
    --prompt "A man and a women passionat"  \  
    --output-path output.mp4
