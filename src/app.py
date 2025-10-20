
import os
import argparse
import cv2
import numpy as np
from dotenv import load_dotenv
from openvino.runtime import Core

load_dotenv()

DEVICE = os.getenv("DEVICE", "CPU")  # CPU (macOS) or MYRIAD (Linux + NCS)
MODEL_XML = os.getenv("MODEL_XML", "models/public/mobilenet-ssd/FP16/mobilenet-ssd.xml")
MODEL_BIN = MODEL_XML.replace(".xml", ".bin")

LABELS = [
    "background","aeroplane","bicycle","bird","boat","bottle","bus",
    "car","cat","chair","cow","diningtable","dog","horse","motorbike",
    "person","pottedplant","sheep","sofa","train","tvmonitor"
]

def parse_args():
    ap = argparse.ArgumentParser(description="NCS/CPU Object Detection (OpenVINO)")
    ap.add_argument("--headless", action="store_true", help="Run without GUI; save frames with detections")
    ap.add_argument("--output", default="runs/frames", help="Output directory for saved frames in headless mode")
    ap.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    ap.add_argument("--confidence", type=float, default=0.5, help="Detection threshold")
    return ap.parse_args()

def main():
    args = parse_args()
    print(f"[INFO] Device: {DEVICE}")
    print(f"[INFO] Model:  {MODEL_XML}")
    print(f"[INFO] Headless: {args.headless}")

    # Initialize OpenVINO
    ie = Core()
    model = ie.read_model(model=MODEL_XML, weights=MODEL_BIN)
    compiled = ie.compile_model(model=model, device_name=DEVICE)
    
    # svytla: original
    # output = compiled.outputs[0]
    input_layer = compiled.inputs[0]
    output_layer = compiled.outputs[0]


    # Camera
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Camera not accessible. Try a different index or check permissions.")

    # Prepare output dir if headless
    if args.headless:
        os.makedirs(args.output, exist_ok=True)

    frame_id = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Preprocess to 300x300 NCHW
        resized = cv2.resize(frame, (300, 300))

        # Detect expected layout from the compiled model
        ishape = list(input_layer.shape)  # e.g. [1,300,300,3]
 
        if len(ishape) == 4 and ishape[1] == 3:
            # NCHW
            blob = resized.transpose(2, 0 , 1)[None, :, :].astype("float32")  # 1x300x300x3
        else:
            blob = resized[None, :, :, :].astype("float32")  # 1x300x300x3

        # svytla: original
        # blob = resized.transpose(2, 0, 1)[None, :, :, :]  # 1x3x300x300

        # Inference
        # svytla: original
        # res = compiled([blob])[output]
        res = compiled([blob])[output_layer]

        # Draw/save detections
        detected = False
        for det in res[0][0]:
            conf = float(det[2])
            if conf < args.confidence:
                continue
            cls_id = int(det[1])
            h, w = frame.shape[:2]
            x1 = int(det[3] * w); y1 = int(det[4] * h)
            x2 = int(det[5] * w); y2 = int(det[6] * h)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{LABELS[cls_id]} {conf:.2f}" if 0 <= cls_id < len(LABELS) else f"id{cls_id} {conf:.2f}"
            cv2.putText(frame, label, (x1, max(15, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            detected = True

        if args.headless:
            # Save only if something was detected
            if detected:
                out_path = os.path.join(args.output, f"frame_{frame_id:06d}.jpg")
                cv2.imwrite(out_path, frame)
        else:
            cv2.imshow("NCS/Object Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_id += 1

    cap.release()
    if not args.headless:
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
