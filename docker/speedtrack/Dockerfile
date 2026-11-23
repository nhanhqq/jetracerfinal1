FROM quangnhan2006/jetracer-yolo:jp4-gst-stable-20260812

ENV NVIDIA_DISABLE_REQUIRE=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    SPEEDTRACK_BACKEND=auto \
    LD_LIBRARY_PATH=/opt/image-cublas/usr/local/cuda-10.2/targets/aarch64-linux/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64

WORKDIR /workspace/jetracer_speedtrack

# Keep the TensorRT 8.2 compatible cuBLAS package inside the image so startup
# does not depend on a temporary host directory or network access.
RUN set -eux; \
    apt-get download libcublas10=10.2.3.300-1; \
    mkdir -p /opt/image-cublas; \
    dpkg-deb -x libcublas10_10.2.3.300-1_arm64.deb /opt/image-cublas; \
    rm -f libcublas10_10.2.3.300-1_arm64.deb

# JetCam and the CUDA/TensorRT stack are already provided by the base image.
# Install the JetRacer Python API at image build time rather than on first boot.
RUN python3 -m pip install --no-deps \
    git+https://github.com/NVIDIA-AI-IOT/jetracer.git

COPY . /workspace/jetracer_speedtrack/
COPY speedtrack-entrypoint.sh /usr/local/bin/speedtrack-entrypoint
RUN chmod 0755 /usr/local/bin/speedtrack-entrypoint

EXPOSE 8890
ENTRYPOINT ["/usr/local/bin/speedtrack-entrypoint"]
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8890", "--no-browser", "--allow-root", "--ServerApp.port_retries=0"]
