import cv2
import time
import threading
import requests
from ultralytics import YOLO
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
ESP32_IP        = "192.168.4.1"           # Modifier si besoin
ESP32_BUZZ_URL  = f"http://{ESP32_IP}/buzz"
ESP32_ENABLED   = True                    # Mettre False pour tester sans ESP32
CONFIDENCE_MIN  = 0.5
COOLDOWN_SEC    = 3.0
MODEL_PATH      = "best.pt"
CAMERA_INDEX    = 0

# ─────────────────────────────────────────────
#  ÉTAT GLOBAL (thread-safe avec lock)
# ─────────────────────────────────────────────
state_lock = threading.Lock()
app_state = {
    "detected":          False,
    "class_name":        "",
    "confidence":        0.0,
    "total_detections":  0,
    "last_buzz_time":    0.0,
}

# ─────────────────────────────────────────────
#  CHARGEMENT DU MODÈLE YOLO
# ─────────────────────────────────────────────
print("[IFAS] Chargement du modèle YOLO…")
model = YOLO(MODEL_PATH)
print("[IFAS] Modèle chargé ✓")

# ─────────────────────────────────────────────
#  SIGNAL ESP32 (thread séparé, non bloquant)
# ─────────────────────────────────────────────
def send_buzz_signal():
    if not ESP32_ENABLED:
        return
    def _send():
        try:
            requests.get(ESP32_BUZZ_URL, timeout=2)
            print(f"[IFAS] Signal buzz envoyé → {ESP32_BUZZ_URL}")
        except Exception:
            pass  # ESP32 injoignable — silencieux
    threading.Thread(target=_send, daemon=True).start()

# ─────────────────────────────────────────────
#  GÉNÉRATION DES FRAMES MJPEG
# ─────────────────────────────────────────────
def generate_frames():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("[IFAS] ERREUR : caméra USB introuvable (index 0).")
        # Retourner une image d'erreur en boucle
        error_frame = cv2.imencode(
            ".jpg",
            cv2.putText(
                __import__("numpy").zeros((480, 640, 3), dtype=__import__("numpy").uint8),
                "CAMERA NOT FOUND", (80, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 60, 20), 2
            )
        )[1].tobytes()
        while True:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + error_frame + b"\r\n")
            time.sleep(0.1)
        return

    print("[IFAS] Caméra USB ouverte ✓")

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        # ── Inférence YOLO ──
        results = model(frame, verbose=False)
        detected_now = False
        best_class    = ""
        best_conf     = 0.0

        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                if conf >= CONFIDENCE_MIN:
                    cls_id     = int(box.cls[0])
                    cls_name   = model.names[cls_id]
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    # Dessiner la bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 80), 2)
                    label = f"{cls_name} {conf:.0%}"
                    cv2.putText(frame, label, (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 80), 2)

                    if conf > best_conf:
                        detected_now = True
                        best_class   = cls_name
                        best_conf    = conf

        # ── Mise à jour état global ──
        now = time.time()
        with state_lock:
            if detected_now:
                app_state["detected"]    = True
                app_state["class_name"]  = best_class
                app_state["confidence"]  = round(best_conf, 3)
                app_state["total_detections"] += 1

                # Cooldown ESP32
                if now - app_state["last_buzz_time"] >= COOLDOWN_SEC:
                    app_state["last_buzz_time"] = now
                    send_buzz_signal()
            else:
                app_state["detected"]   = False
                app_state["class_name"] = ""
                app_state["confidence"] = 0.0

        # ── Encoder en JPEG ──
        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buffer.tobytes()
            + b"\r\n"
        )

# ─────────────────────────────────────────────
#  APPLICATION FASTAPI
# ─────────────────────────────────────────────
app = FastAPI(title="IFAS — Insect Field Analysis System")

@app.get("/video_feed")
def video_feed():
    """Stream MJPEG annoté en temps réel."""
    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@app.get("/status")
def status():
    """État courant de la détection (pollé toutes les 500ms par le frontend)."""
    with state_lock:
        return JSONResponse(content={
            "detected":         app_state["detected"],
            "class":            app_state["class_name"],
            "confidence":       app_state["confidence"],
            "total_detections": app_state["total_detections"],
        })

@app.get("/", response_class=HTMLResponse)
def index():
    """Sert l'interface principale."""
    html_path = Path(__file__).parent / "index.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>index.html introuvable</h1>", status_code=404)
