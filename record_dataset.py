from pathlib import Path
import argparse
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = Path("models") / "face_landmarker.task"

# Mouth landmark indices from the MediaPipe face mesh / landmarker.
MOUTH_LANDMARKS = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 308, 324, 318, 402, 14, 87, 178, 88, 95,
    185, 40, 39, 37, 0, 267, 269, 270, 409, 415,
    310, 311, 312, 13, 82, 81, 80, 191, 78, 95,
]


def ensure_model() -> Path:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        print(f"Downloading MediaPipe face landmarker model to {MODEL_PATH}...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def build_landmarker() -> vision.FaceLandmarker:
    model_path = ensure_model()
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
    )
    return vision.FaceLandmarker.create_from_options(options)


def get_word() -> str:
    parser = argparse.ArgumentParser(description="Record mouth crops for a target word")
    parser.add_argument("--word", help="Target word folder name, for example hello")
    args = parser.parse_args()

    word = args.word or input("Enter word to record: ").strip()
    if not word:
        raise SystemExit("No word provided.")

    return word.lower()


def main() -> None:
    word = get_word()
    save_dir = Path("dataset") / word
    save_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(0)
    cv2.namedWindow("Dataset Recorder", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Mouth Crop", cv2.WINDOW_NORMAL)

    frame_count = 0

    print("Press 's' to save mouth frame")
    print("Press 'q' to quit")
    print(f"Saving to: {save_dir}")

    with build_landmarker() as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            results = landmarker.detect(mp_image)

            h, w, _ = frame.shape
            mouth_crop = None

            if results.face_landmarks:
                face_landmarks = results.face_landmarks[0]
                lip_points = []

                for idx in MOUTH_LANDMARKS:
                    landmark = face_landmarks[idx]
                    x = int(landmark.x * w)
                    y = int(landmark.y * h)
                    lip_points.append((x, y))
                    cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

                xs = [point[0] for point in lip_points]
                ys = [point[1] for point in lip_points]

                x_min = max(min(xs) - 20, 0)
                x_max = min(max(xs) + 20, w)
                y_min = max(min(ys) - 20, 0)
                y_max = min(max(ys) + 20, h)

                if x_max > x_min and y_max > y_min:
                    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
                    mouth_crop = frame[y_min:y_max, x_min:x_max]

            if mouth_crop is not None and mouth_crop.size != 0:
                cv2.imshow("Mouth Crop", mouth_crop)
            else:
                blank = np.full((200, 320, 3), 255, dtype=np.uint8)
                cv2.putText(blank, "No mouth detected", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
                cv2.imshow("Mouth Crop", blank)

            cv2.putText(
                frame,
                f"Word: {word} | Saved: {frame_count}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                "Press s to save, q to quit",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.imshow("Dataset Recorder", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s") and mouth_crop is not None and mouth_crop.size != 0:
                filename = save_dir / f"{frame_count}.jpg"
                cv2.imwrite(str(filename), mouth_crop)
                print(f"Saved: {filename}")
                frame_count += 1
            elif key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()