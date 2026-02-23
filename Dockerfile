# Use a minimal Python base image (adjust version as needed)
# https://catalog.ngc.nvidia.com/orgs/nvidia/containers/cuda/

# FROM nvcr.io/nvidia/driver:580.126.16-ubuntu24.04
# FROM nvcr.io/nvidia/pytorch:26.01-py3
# 12.8.1-runtime-ubuntu24.04
FROM nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu24.04
# TODO update to Cuda 13.0.0
# https://catalog.ngc.nvidia.com/orgs/nvidia/containers/cuda?version=13.0.0-runtime-ubuntu24.04
# FROM nvcr.io/nvidia/cuda:13.0.1-cudnn-devel-ubuntu24.04

# Set the working directory in the container
WORKDIR /workspace
# Install necessary dependencies (adjust as needed)
RUN apt-get update && apt-get install -y \
    python3 \
    python3-dev \
    python3-pip \
    wget \
    gnupg \
    software-properties-common \
    git \
    && rm -rf /var/lib/apt/lists/*

# 1. Remove the restriction (cleanest approach for containers)
RUN rm -f /usr/lib/python*/EXTERNALLY-MANAGED

# Make `python` available and not just `python3`
RUN ln -sf /usr/bin/python3 /usr/bin/python

# Upgrade pip
# RUN python -m pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA 12.8 (supports Blackwell/CC 12.1)
# RUN pip install torch torchvision torchaudio \
#     --index-url https://download.pytorch.org/whl/cu128


# pip install cuda-toolkit[all] - cuda-libraries-dev, cuda-nvcc, cuda-nvtx, cuda-cupti

# https://docs.nvidia.com/cuda/cuda-installation-guide-linux/
# for torchcodec some libs are missing - find /usr -name "libnppicc.so.13", aso.
# https://github.com/meta-pytorch/torchcodec?tab=readme-ov-file#installing-cuda-enabled-torchcodec
# seems like we need conda https://docs.nvidia.com/cuda/cuda-installation-guide-linux/
# RUN arch=$(uname -m) && \
#     if [ "$arch" = "x86_64" ]; then \
#     MINICONDA_URL="https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"; \
#     elif [ "$arch" = "aarch64" ]; then \
#     MINICONDA_URL="https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-aarch64.sh"; \
#     else \
#     echo "Unsupported architecture: $arch"; \
#     exit 1; \
#     fi && \
#     wget $MINICONDA_URL -O miniconda.sh && \
#     mkdir -p /root/.conda && \
#     bash miniconda.sh -b -p /root/miniconda3 && \
#     rm -f miniconda.sh

# install ffmpeg for torchcodec https://github.com/meta-pytorch/torchcodec?tab=readme-ov-file#installing-cuda-enabled-torchcodec
RUN apt-get update && apt-get install -y ffmpeg
# https://pypi.org/project/cuda-toolkit/13.1.1/
RUN pip install cuda-toolkit[npp,nvrtc]
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib/:$LD_LIBRARY_PATH
# as for torchcodec the libnvrtc.so.13 needs to be linked - find /usr -name "libnvrtc.so.13" 2>/dev/null
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH
# or cu130 nightly https://discuss.pytorch.org/t/dgx-spark-gb10-cuda-13-0-python-3-12-sm-121/223744
RUN pip install --pre torch torchvision torchaudio torchcodec\
    --index-url https://download.pytorch.org/whl/nightly/cu130
# find /usr -name "libtorchcodec_core4.so" 2>/dev/null
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/torchcodec:$LD_LIBRARY_PATH

# 02/18/2026: pin the nightlys
# RUN pip install \
#     --pre \
#     --index-url https://download.pytorch.org/whl/nightly/cu126 \
#     torch==2.7.0.dev20250215+cu126 \
#     torchvision==0.22.0.dev20250215+cu126 \
#     torchaudio==2.6.0.dev20250215+cu126 \
#     torchcodec==0.3.0.dev20250215+cu126

# RUN git clone https://github.com/Lightricks/LTX-Video.git
# WORKDIR /workspace/LTX-Video
RUN git clone https://github.com/Lightricks/LTX-2.git
WORKDIR /workspace/LTX-2

# Install UV (adjust the version as needed) https://docs.astral.sh/uv/guides/integration/docker/#installing-uv
# COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# https://devguide.python.org/versions/
# RUN uv venv --python 3.13

# because of torchcodec not supported in aarch64 https://github.com/meta-pytorch/torchcodec/issues/569
COPY ./LTX-2/packages ./packages 

# Install the workspace packages with pip
# Don't install dependencies  NVIDIA-specific PyTorch build conflict! You're using NVIDIA's optimized PyTorch (from their container or Jetson/NGC builds), and pip is replacing it with the standard PyTorch from PyPI
RUN pip install -e ./packages/ltx-core 
RUN pip install -e ./packages/ltx-pipelines
# RUN pip install -e ./packages/ltx-trainer

# Downgrade transformers library: https://github.com/Lightricks/LTX-2/issues/116
RUN pip install transformers==4.57.6 --upgrade

#Optimizd Version by using xformers https://github.com/facebookresearch/xformers/issues/1142
#RUN pip install -v --no-build-isolation git+https://github.com/facebookresearch/xformers.git@v0.0.33.post1#egg=xformers

# https://developer.nvidia.com/blog/train-an-llm-on-an-nvidia-blackwell-desktop-with-unsloth-and-scale-it/#handling_issues_with_xformers%C2%A0
# from: https://raw.githubusercontent.com/unslothai/notebooks/main/Dockerfile_DGX_Spark
# Set CUDA environment variables

# ENV CUDA_HOME=/usr/local/cuda-12.8
# ENV CUDA_PATH=$CUDA_HOME
# ENV PATH=$CUDA_HOME/bin:$PATH
# ENV LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
# ENV C_INCLUDE_PATH=$CUDA_HOME/include:$C_INCLUDE_PATH
# ENV CPLUS_INCLUDE_PATH=$CUDA_HOME/include:$CPLUS_INCLUDE_PATH

# Install triton from source for latest blackwell support

# RUN git clone https://github.com/triton-lang/triton.git && \
#     cd triton && \
#     git checkout c5d671f91d90f40900027382f98b17a3e04045f6 && \
#     pip install -r python/requirements.txt && \
#     pip install . && \
#     cd ..

# Install xformers from source for blackwell support

# RUN git clone -b v0.0.33 --depth=1 https://github.com/facebookresearch/xformers --recursive && \
#     cd xformers && \
#     export TORCH_CUDA_ARCH_LIST="12.1" && \
#     python setup.py install && \
#     cd ..
# ^ causes Errors
# xFormers wasn't build with CUDA support
# requires device with capability < (5, 0) but your GPU has capability (12, 1) (too new)

# RUN uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
# https://github.com/meta-pytorch/torchcodec/issues/569#issuecomment-3789695721
# RUN pip install torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130 --no-deps
# RUN uv pip install torch torchvision torchaudio torchcodec --index-url https://download.pytorch.org/whl/cu130 --upgrade
# torchcodec-0.10.0+cu130-cp313-cp313-manylinux_2_28_aarch64.wh needs python 3.13
# RUN  uv pip install torchcodec --index-url https://download.pytorch.org/whl/cu130 --prerelease=allow
# ENV PIP_INDEX_STRATEGY=unsafe-best-match
# RUN pip install torchcodec --index-url https://download.pytorch.org/whl/cu130

# if necessary! Re-install NVIDIA's specific version
# RUN pip install torch==2.10.0a0+a36e1d39eb.nv26.1.42222806 torchvision --extra-index-url https://pypi.nvidia.com --force-reinstall

# Set the entry point for the container (adjust as needed)
COPY entrypoint.sh /workspace/entrypoint.sh
RUN chmod +x /workspace/entrypoint.sh

ENTRYPOINT ["/workspace/entrypoint.sh"]
CMD ["/usr/local/bin/nvidia-driver", "nvidia-smi"]
