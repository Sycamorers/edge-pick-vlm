#!/usr/bin/env bash
set -euo pipefail

if [ "${EUID}" -eq 0 ]; then
  SUDO=""
else
  SUDO="sudo"
fi

${SUDO} apt-get update
${SUDO} apt-get install -y \
  python3 \
  python3-pip \
  python3-numpy \
  python3-opencv \
  python3-setuptools \
  curl \
  wget

python3 - <<'PY'
import sys
print('python3:', sys.version.replace('\n', ' '))
import numpy as np
import cv2
print('numpy:', np.__version__)
print('opencv:', cv2.__version__)
print('sanity_check: OK')
PY

echo "Minimal Jetson setup complete."
