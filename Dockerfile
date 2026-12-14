# Dockerfile for XgoDuck SuperMimic Hands-On Workshop on AMD ROCm
# Build:
#   docker build --build-arg HIP_ARCH=gfx1100 -t xgoduck-supermimic-rocm .
# Run:
#   docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add video \
#     --ipc=host --shm-size=16g -p 8888:8888 xgoduck-supermimic-rocm

FROM rocm/pytorch:rocm7.2_ubuntu24.04_py3.12_pytorch_release_2.10.0

ARG HIP_ARCH=gfx1100
ENV DEBIAN_FRONTEND=noninteractive \
    MUJOCO_GL=osmesa \
    XGO_HIP_GRAPHS=0 \
    JUPYTER_IP=0.0.0.0 \
    JUPYTER_PORT=8888

WORKDIR /workspace/xgoduck-supermimic-amd-workshop
COPY . /workspace/xgoduck-supermimic-amd-workshop

RUN HIP_ARCH=${HIP_ARCH} bash scripts/setup_rocm_env.sh

EXPOSE 8888
CMD ["bash", "scripts/start_jupyter_lab.sh"]
