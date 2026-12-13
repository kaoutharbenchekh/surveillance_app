# Système de surveillance vidéo par détection d'objets (YOLO)

Implémentation du cas d'application **« Surveillance vidéo »** présenté dans
le rapport, reproduisant fidèlement le pipeline décrit :

```
Acquisition vidéo → Détection (YOLO) → Suivi (tracking) →
Règles métier (zone interdite) → Notification (alerte + capture + log)
```

## Aide-mémoire des commandes

```bash
# Installer les dépendances (une seule fois)
pip install -r requirements.txt

# Générer une vidéo de test (optionnel, une vidéo est déjà fournie)
python3 generate_demo_video.py

# Lancer la surveillance sur un fichier vidéo
python3 main.py --source videos/demo_surveillance.mp4 --output videos/output_annotated.mp4

# Lancer la surveillance sur la webcam par défaut
python3 main.py --source 0

# Lancer avec un modèle plus précis (plus lent)
python3 main.py --source 0 --model yolov8s.pt

# Consulter le journal des alertes généré
cat alerts/alertes.csv          # Linux/Mac
type alerts\alertes.csv          # Windows
```

| Option | Rôle | Valeur par défaut |
|---|---|---|
| `--source` | Vidéo à traiter, ou `0` pour la webcam par défaut (`1`, `2`... pour une autre caméra) | `videos/demo_surveillance.mp4` |
| `--output` | Chemin de la vidéo annotée générée en sortie | `videos/output_annotated.mp4` |
| `--model` | Poids YOLO à utiliser (`yolov8n.pt` = rapide/léger, `yolov8s.pt`/`yolov8m.pt` = plus précis/lent) | `yolov8n.pt` |


## Architecture du code

| Fichier | Rôle |
|---|---|
| `main.py` | Pipeline principal : boucle vidéo, détection, tracking, alertes |
| `zone.py` | Définition d'une zone polygonale et test d'intrusion |
| `generate_demo_video.py` | Génère une vidéo de test à partir d'une photo réelle (effet Ken Burns) |
| `requirements.txt` | Dépendances Python |
| `videos/` | Vidéo source et vidéo annotée en sortie |
| `alerts/` | Journal CSV des alertes + captures d'écran des intrusions |

## Choix techniques

- **Détecteur : YOLOv8** (Ultralytics) — successeur direct de YOLOv5, même
  famille d'architecture *one-stage* (backbone CSPDarknet + neck PANet +
  tête multi-échelle), retenue dans le rapport pour son excellent
  compromis vitesse/précision, adapté au temps réel.
- **Tracking : ByteTrack**, intégré nativement à Ultralytics via
  `model.track(...)`. Il joue le même rôle que DeepSORT mentionné dans le
  rapport : associer les détections d'une frame à l'autre pour attribuer
  un identifiant persistant à chaque personne/véhicule.
- **Zone d'intrusion** : polygone défini par des coordonnées pixels ;
  le test d'intrusion se fait sur le point bas-centre de la boîte
  englobante (approximation de la position des pieds au sol).
- **Notification** : à chaque nouvelle entrée d'un objet dans la zone,
  une ligne est ajoutée à `alerts/alertes.csv` (horodatage, ID, classe,
  confiance) et une capture d'écran est sauvegardée.

## Installation

```bash
pip install -r requirements.txt
```

Le poids `yolov8n.pt` (~6 Mo, variante légère "nano") est téléchargé
automatiquement au premier lancement.

## Utilisation

```bash
# 1. Générer une vidéo de démonstration (optionnel, déjà fournie)
python3 generate_demo_video.py

# 2. Lancer la surveillance sur cette vidéo
python3 main.py --source videos/demo_surveillance.mp4 --output videos/output_annotated.mp4

# Sur un flux webcam en direct :
python3 main.py --source 0
```

## Adapter à un cas réel

- Remplacer `videos/demo_surveillance.mp4` par un flux RTSP/caméra IP réel
  (OpenCV lit nativement les URL RTSP en `--source`).
- Ajuster les coordonnées de `system.set_zone(...)` dans `main.py` aux
  limites réelles de la zone à surveiller sur l'image.
- Passer à un modèle plus précis (`yolov8s.pt`, `yolov8m.pt`) si la scène
  est complexe, au prix d'une vitesse d'inférence réduite.
- Brancher `_log_alert()` sur un canal réel (e-mail, SMS, webhook Slack,
  notification push) plutôt que sur le simple fichier CSV de démonstration.

## Limites de cette démonstration

La vidéo de test est générée par un panoramique/zoom synthétique sur une
photo réelle (les personnes détectées sont donc de vraies personnes, mais
leur mouvement dans la scène est simulé par le mouvement de « caméra »,
faute de pouvoir télécharger une vraie séquence de vidéosurveillance dans
cet environnement). Le pipeline de détection, de tracking et d'alerte
est en revanche pleinement fonctionnel et directement réutilisable sur un
flux vidéo réel.