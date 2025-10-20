
# NCS Object Detection (OpenVINO)

Portable starter repo to run real‑time object detection with an Intel Movidius Neural Compute Stick (NCS/NCS2) or CPU fallback.

## Quickstart (Linux with NCS)
```bash
make setup fetch
make run-myriad     # DEVICE=MYRIAD
```

## Quickstart (macOS, CPU only)
```bash
make setup fetch
make run-cpu        # DEVICE=CPU
```

## Repo layout
```
ncs-object-detect/
├─ src/app.py                # main app (selects device via .env)
├─ scripts/fetch_models.sh   # downloads/converts MobileNet-SSD
├─ models/                   # model artifacts go here
├─ requirements.txt          # cross-platform python deps
├─ .env.example              # DEVICE and model path
├─ Makefile                  # convenience targets
└─ .devcontainer/            # optional Dev Container
```

## Notes
- On Linux, ensure udev rules for MYRIAD are installed (provided by OpenVINO). Replug the stick after install.
- On macOS, MYRIAD is not supported; use `DEVICE=CPU` or Remote‑SSH into a Linux box with the stick.
- Models are fetched locally (not stored in git). See `scripts/fetch_models.sh`.


## Remote-SSH from macOS → Linux (for hardware runs)
1. Install **VS Code** and the **Remote - SSH** extension.
2. Add your Linux box to `~/.ssh/config`, e.g.:
   ```
   Host my-linux-ncs
     HostName 192.168.1.50
     User yourname
     IdentityFile ~/.ssh/id_rsa
   ```
3. In VS Code, **Remote-SSH: Connect to Host...** → `my-linux-ncs`.
4. Open this repo folder on the remote machine.
5. Run `make setup && make fetch && make run-myriad` (stick must be plugged into the Linux host).

## Headless mode (no GUI)
You can run without a display and save detections to disk:

```bash
# CPU (macOS or server)
python -m src.app --headless --output runs/frames

# MYRIAD (Linux + NCS)
DEVICE=MYRIAD python -m src.app --headless --output runs/frames
```

Environment variables supported:
- `DEVICE` (default `CPU`): set to `MYRIAD` on Linux with the stick
- `MODEL_XML`: override model path if needed


## Docker (Linux host) with USB pass-through (MYRIAD in container)
This lets you run the app inside a container while accessing the Movidius stick via `/dev/bus/usb`.

### Build & run (headless default)
```bash
# On a Linux machine with the stick plugged in:
docker compose up --build app
# Frames with detections will be saved in ./runs/frames on the host.
```

### Optional: GUI window (X11) on Linux host
Uncomment the `DISPLAY` env and the `/tmp/.X11-unix` volume in `docker-compose.yml`, then:
```bash
xhost +local:root
docker compose up --build app
```

### Notes
- The service runs as root and with `privileged: true` to simplify USB access.
- Ensure your user has permission to access `/dev/video0` if you enable the webcam device mapping.
- Inside the container you can override the command, e.g. to run windowed:
  ```bash
  docker compose run --rm app bash -lc "python -m src.app"
  ```
