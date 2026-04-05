"""
IFAS — Diagnostic caméras
Lance ce script pour trouver l'index de ta caméra USB externe.
Usage : python find_cameras.py
"""
import cv2

print("=" * 50)
print("  IFAS — Recherche des caméras disponibles")
print("=" * 50)

found = []

for index in range(6):  # Teste les index 0 à 5
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # CAP_DSHOW = Windows natif
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"  ✅ Index {index} → Caméra détectée ({w}x{h})")
            found.append(index)
        else:
            print(f"  ⚠️  Index {index} → Ouverte mais pas de frame")
        cap.release()
    else:
        print(f"  ❌ Index {index} → Aucune caméra")

print("=" * 50)
if found:
    print(f"  Caméras valides trouvées aux index : {found}")
    print(f"  👉 Ta caméra USB externe est probablement l'index : {found[-1]}")
    print(f"     Dans main.py, change : CAMERA_INDEX = {found[-1]}")
else:
    print("  Aucune caméra trouvée. Vérifie le branchement USB.")
print("=" * 50)