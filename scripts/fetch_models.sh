
#!/usr/bin/env bash
set -euo pipefail

# Ensure tools are present
python -m pip install --upgrade pip openvino-dev openvino

# Fetch & convert MobileNet-SSD from Open Model Zoo
mkdir -p models
omz_downloader --name mobilenet-ssd --output_dir models
omz_converter  --name mobilenet-ssd --download_dir models --output_dir models

echo "Models ready. Example XML at:"
echo "  models/public/mobilenet-ssd/FP16/mobilenet-ssd.xml"
