# 🌿 IFAS — Insect Field Analysis System

Système de détection d'insectes en temps réel pour rover agricole.
Stack : FastAPI + OpenCV + YOLOv8 + HTML/JS vanilla.

---

## 1. Prérequis

- **Python 3.10 ou supérieur** → https://www.python.org/downloads/
  - ✅ Cocher "Add Python to PATH" lors de l'installation
- **pip** (inclus avec Python 3.10+)
- **Git** (optionnel)
- Caméra USB branchée sur le PC du rover
- Fichier `best.pt` (modèle YOLOv8 entraîné)

Vérifier l'installation Python :
```
python --version
pip --version
```

---

## 2. Installation — Créer l'environnement virtuel (Windows)

Ouvrir un terminal (PowerShell ou CMD) dans le dossier `IFAS/` :

```bat
:: Créer le venv
python -m venv venv

:: Activer le venv
venv\Scripts\activate

:: Vérifier (le prompt affiche "(venv)")
python --version

:: Installer les dépendances
pip install -r requirements.txt
```

> ⚠️ Si pip affiche une erreur SSL sur Windows, ajouter : `--trusted-host pypi.org --trusted-host files.pythonhosted.org`

---

## 3. Placer le modèle YOLO

Copier votre fichier `best.pt` **directement à la racine** du dossier `IFAS/` :

```
IFAS/
├── main.py
├── index.html
├── requirements.txt
├── README.md
└── best.pt          ← ICI
```

---

## 4. Connexion au hotspot WiFi ESP32

Avant de lancer l'application :

1. Allumer le rover / l'ESP32
2. Sur le PC Windows → Paramètres réseau → Wi-Fi
3. Se connecter au réseau WiFi de l'ESP32 (ex : `ROVER_AP` ou `ESP32-IFAS`)
4. Une fois connecté, l'ESP32 est joignable à l'adresse `192.168.4.1`

> 💡 **Tester sans ESP32** : ouvrir `main.py` et mettre `ESP32_ENABLED = False` (ligne 14)

---

## 5. Lancer l'application

Dans le terminal avec le venv activé :

```bat
uvicorn main:app --host 0.0.0.0 --port 8000
```

Vous devez voir :
```
[IFAS] Chargement du modèle YOLO…
[IFAS] Modèle chargé ✓
INFO:     Uvicorn running on http://0.0.0.0:8000
```

---

## 6. Ouvrir l'interface

Dans votre navigateur (Chrome recommandé) :

```
http://localhost:8000
```

Vous verrez le flux vidéo annoté en temps réel avec les détections YOLO.

---

## 7. Modifier l'IP de l'ESP32

Si votre ESP32 n'est pas à l'adresse `192.168.4.1`, ouvrir `main.py` et modifier la ligne :

```python
ESP32_IP = "192.168.4.1"   # ← Mettre l'IP correcte ici
```

Vous pouvez aussi changer l'endpoint du buzzer :
```python
ESP32_BUZZ_URL = f"http://{ESP32_IP}/buzz"   # ← Adapter à votre firmware ESP32
```

---

## 8. Structure du projet

```
IFAS/
├── main.py            # Backend FastAPI : stream MJPEG + inférence YOLO + signal ESP32
├── index.html         # Interface utilisateur (single-page HTML/CSS/JS)
├── requirements.txt   # Dépendances Python
├── README.md          # Ce fichier
└── best.pt            # Modèle YOLOv8 (à fournir)
```

### Endpoints disponibles

| Endpoint       | Méthode | Description                                          |
|----------------|---------|------------------------------------------------------|
| `/`            | GET     | Interface HTML principale                            |
| `/video_feed`  | GET     | Stream MJPEG annoté (bounding boxes)                 |
| `/status`      | GET     | JSON `{detected, class, confidence, total_detections}` |

---

## 9. Dépannage

| Problème | Solution |
|---|---|
| `CAMERA NOT FOUND` dans le flux | Vérifier que la caméra est branchée. Essayer `CAMERA_INDEX = 1` dans `main.py` |
| `ModuleNotFoundError: ultralytics` | Relancer `pip install -r requirements.txt` dans le venv activé |
| `best.pt` introuvable | Vérifier que le fichier est bien à la racine `IFAS/` |
| ESP32 injoignable | Normal si non connecté — l'app continue sans le buzzer. Vérifier la connexion WiFi. |
| Port 8000 occupé | Changer : `uvicorn main:app --port 8080` et aller sur `http://localhost:8080` |

---

## 10. Arrêter l'application

Dans le terminal : `Ctrl + C`

Pour désactiver le venv : `deactivate`
