import cv2
import os

SRC_IMAGE = "photo1.jpg"       # remplace par une photo avec des personnes
OUT_VIDEO = "videos/demo_surveillance.mp4"
DURATION_SEC, FPS = 6, 20
OUT_W, OUT_H = 960, 540

def generate(src_image=SRC_IMAGE, out_video=OUT_VIDEO,
             duration_sec=DURATION_SEC, fps=FPS):
    img = cv2.imread(src_image)
    if img is None:
        raise FileNotFoundError(f"Image source introuvable : {src_image}")

    h, w = img.shape[:2]
    n_frames = duration_sec * fps
    os.makedirs(os.path.dirname(out_video), exist_ok=True)
    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"),
                              fps, (OUT_W, OUT_H))

    zoom_start, zoom_end = 1.15, 1.0
    for i in range(n_frames):
        t = i / max(n_frames - 1, 1)
        zoom = zoom_start + (zoom_end - zoom_start) * t
        crop_w, crop_h = int(w / zoom), int(h / zoom)
        x = int((w - crop_w) * t)
        y = int((h - crop_h) * 0.5)
        crop = img[y:y + crop_h, x:x + crop_w]
        writer.write(cv2.resize(crop, (OUT_W, OUT_H)))

    writer.release()
    print(f"Vidéo générée : {out_video}")

if __name__ == "__main__":
    generate()