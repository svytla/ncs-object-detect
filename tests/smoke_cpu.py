
# Minimal CPU smoke test: imports, downloads MobileNet-SSD, loads & runs a dummy inference.
import os, sys, numpy as np
from openvino.runtime import Core

def main():
    # Prepare model paths (CI uses CPU only)
    model_xml = "models/public/mobilenet-ssd/FP16/mobilenet-ssd.xml"
    model_bin = model_xml.replace(".xml", ".bin")

    # If model artifacts are missing, fail early (CI should run fetch script first)
    if not os.path.exists(model_xml) or not os.path.exists(model_bin):
        raise SystemExit("Model artifacts not found. Did you run scripts/fetch_models.sh?")

    # Create a dummy input (1x3x300x300)
    blob = np.zeros((1,3,300,300), dtype=np.float32)

    ie = Core()
    model = ie.read_model(model=model_xml, weights=model_bin)
    compiled = ie.compile_model(model=model, device_name="CPU")
    output = compiled.outputs[0]

    res = compiled([blob])[output]
    # Just assert output shape sanity
    assert res.ndim >= 2, "Unexpected output shape"
    print("Smoke test OK")

if __name__ == "__main__":
    main()
