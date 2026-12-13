import argparse
import csv
import os
import time
from datetime import datetime

import cv2
from ultralytics import YOLO

from zone import SurveillanceZone

SURVEILLANCE_CLASSES = {0: "personne", 1: "velo", 2: "voiture",
                         3: "moto", 5: "bus", 7: "camion"}

ALERTS_DIR = "alerts"
LOG_FILE = os.path.join(ALERTS_DIR, "alertes.csv")

class VideoSurveillanceSystem:
    def __init__(self, model_path="yolov8n.pt", conf_threshold=0.35):
        print("Chargement du modèle de détection (YOLOv8)...")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.zone = None
        self.tracks_in_zone = set()
        self.alerted_ids = set()
        self.person_count_total = set()

        os.makedirs(ALERTS_DIR, exist_ok=True)
        self._init_log()

    def _init_log(self):
        if not os.path.exists(LOG_FILE):
            with open(LOG_FILE, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["horodatage", "track_id", "classe",
                                  "evenement", "confiance"])

    def set_zone(self, points, name="Zone interdite"):
        self.zone = SurveillanceZone(points, name=name)

    def _log_alert(self, track_id, cls_name, event, conf):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ts, track_id, cls_name, event, f"{conf:.2f}"])
        print(f"[ALERTE] {ts} | ID {track_id} ({cls_name}) -> {event}")

    def _save_snapshot(self, frame, track_id):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = os.path.join(ALERTS_DIR, f"intrusion_id{track_id}_{ts}.jpg")
        cv2.imwrite(path, frame)
        return path

    def run(self, source, output_path=None, show_progress=True):
        results_generator = self.model.track(
            source=source,
            classes=list(SURVEILLANCE_CLASSES.keys()),
            conf=self.conf_threshold,
            persist=True,
            tracker="bytetrack.yaml",
            stream=True,
            verbose=False,
        )

        writer = None
        frame_idx = 0
        t0 = time.time()

        for result in results_generator:
            frame = result.orig_img.copy()
            h, w = frame.shape[:2]

            if writer is None and output_path:
                writer = cv2.VideoWriter(output_path,
                    cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))

            current_ids_in_zone = set()
            boxes = result.boxes

            if boxes is not None and boxes.id is not None:
                for box, track_id, cls, conf in zip(
                        boxes.xyxy.cpu().numpy(),
                        boxes.id.cpu().numpy().astype(int),
                        boxes.cls.cpu().numpy().astype(int),
                        boxes.conf.cpu().numpy()):

                    cls_name = SURVEILLANCE_CLASSES.get(cls, str(cls))
                    x1, y1, x2, y2 = box.astype(int)

                    if cls_name == "personne":
                        self.person_count_total.add(track_id)

                    in_zone = False
                    if self.zone is not None:
                        in_zone = self.zone.contains_box(box)
                        if in_zone:
                            current_ids_in_zone.add(track_id)
                            if track_id not in self.alerted_ids:
                                self.alerted_ids.add(track_id)
                                self._log_alert(track_id, cls_name,
                                                 "entree_zone_interdite", conf)
                                self._save_snapshot(frame, track_id)

                    box_color = (0, 0, 255) if in_zone else (60, 200, 60)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                    label = f"ID{track_id} {cls_name} {conf:.2f}"
                    cv2.putText(frame, label, (x1, max(y1 - 8, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

            left_zone = self.tracks_in_zone - current_ids_in_zone
            for tid in left_zone:
                self.alerted_ids.discard(tid)
            self.tracks_in_zone = current_ids_in_zone

            if self.zone is not None:
                self.zone.draw(frame, active=len(current_ids_in_zone) > 0)

            info = (f"Frame {frame_idx} | Personnes suivies (total) : "
                    f"{len(self.person_count_total)} | Dans la zone : "
                    f"{len(current_ids_in_zone)}")
            cv2.rectangle(frame, (0, 0), (w, 28), (30, 30, 30), -1)
            cv2.putText(frame, info, (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 1)

            if writer:
                writer.write(frame)
            frame_idx += 1
            if show_progress and frame_idx % 20 == 0:
                print(f"  ... {frame_idx} frames traitées")

        if writer:
            writer.release()

        elapsed = time.time() - t0
        print(f"\nTerminé : {frame_idx} frames en {elapsed:.1f}s "
              f"({frame_idx / max(elapsed, 1e-6):.1f} fps)")
        print(f"Personnes uniques détectées : {len(self.person_count_total)}")


def main():
    parser = argparse.ArgumentParser(description="Surveillance vidéo par YOLO")
    parser.add_argument("--source", default="videos/demo_surveillance.mp4")
    parser.add_argument("--output", default="videos/output_annotated.mp4")
    parser.add_argument("--model", default="yolov8n.pt")
    args = parser.parse_args()

    source = 0 if args.source == "0" else args.source
    system = VideoSurveillanceSystem(model_path=args.model)

    system.set_zone(
        points=[(650, 150), (940, 150), (940, 520), (650, 520)],
        name="Zone interdite"
    )

    system.run(source=source, output_path=args.output)

if __name__ == "__main__":
    main()