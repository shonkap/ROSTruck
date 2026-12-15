#!/usr/bin/env bash
# Let containers use this PC's GPU (for scripts/llm.sh). Ubuntu. Asks for sudo.
#
# Docker Desktop on Linux runs containers in a VM without the GPU. This installs
# the native Docker Engine NEXT TO it (context "default") and, for NVIDIA cards,
# the container toolkit. Docker Desktop and its containers are left alone.
set -euo pipefail
. /etc/os-release
if [ ! -e /etc/apt/sources.list.d/docker.list ] && [ ! -e /etc/apt/sources.list.d/docker.sources ]; then
    sudo install -m 0755 -d /etc/apt/keyrings
    sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" |
        sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
fi
PKGS=(docker-ce docker-ce-cli containerd.io docker-compose-plugin)
if command -v nvidia-smi >/dev/null; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey |
        sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list |
        sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#' |
        sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
    PKGS+=(nvidia-container-toolkit)
fi
sudo apt-get update
sudo apt-get install -y "${PKGS[@]}"
if command -v nvidia-smi >/dev/null; then
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo systemctl restart docker
fi
sudo usermod -aG docker "$USER"
echo
echo "Done. Log out and back in (docker group), then: ./scripts/llm.sh start"
