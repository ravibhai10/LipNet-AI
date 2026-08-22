from pathlib import Path
import argparse
import sys
import urllib.request

import cv2
import numpy as np
from tensorflow.keras.models import load_model

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Make app/ importable so the persistent prediction log resolves.
sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
from prediction_log import append_prediction_log

from mediapipe_utils import ensure_model, MOUTH_LANDMARKS
IMG_SIZE = 64


def build_landmarker():
    model_path = ensure_model()
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
    )
    return vision.FaceLandmarker.create_from_options(options)


from mediapipe_utils import get_dataset_labels


def get_labels():
    return get_dataset_labels()


def predict_image(model, img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    x = np.expand_dims(img, 0)
    probs = model.predict(x)[0]
    idx = int(np.argmax(probs))
    return idx, probs[idx]


def run_image(model, path):
    img = cv2.imread(str(path))
    if img is None:
        print('Failed to read image:', path)
        return
    idx, p = predict_image(model, img)
    labels = get_labels()
    label = labels[idx] if idx < len(labels) else '?'
    print(f'Predicted: {label} ({p*100:.1f}%)')
    append_prediction_log({"prediction": label, "confidence": float(p),
                           "state": "predict_cli_image"})


def run_webcam(model):
    landmarker = build_landmarker()
    cap = cv2.VideoCapture(0)
    print('Press q to quit')
    log_every = 15  # persist a prediction to the log at most ~1x per 0.5 s
    frame_log_counter = 0
    with landmarker:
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
                xs, ys = [], []
                for idx in [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 14, 87, 178, 88, 95]:
                    lm = face_landmarks[idx]
                    x = int(lm.x * w)
                    y = int(lm.y * h)
                    xs.append(x); ys.append(y)
                    cv2.circle(frame, (x, y), 2, (0,255,0), -1)
                x_min = max(min(xs)-20,0); x_max = min(max(xs)+20,w)
                y_min = max(min(ys)-20,0); y_max = min(max(ys)+20,h)
                if x_max>x_min and y_max>y_min:
                    mouth_crop = frame[y_min:y_max, x_min:x_max]
                    cv2.rectangle(frame, (x_min,y_min), (x_max,y_max), (255,0,0), 2)

            if mouth_crop is not None and mouth_crop.size!=0:
                idx, p = predict_image(model, mouth_crop)
                labels = get_labels()
                label = labels[idx] if idx < len(labels) else '?'
                txt = f'{label} ({p*100:.1f}%)'
                cv2.putText(frame, txt, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255),2)
                frame_log_counter += 1
                if frame_log_counter % log_every == 0:
                    append_prediction_log({"prediction": label,
                                           "confidence": float(p),
                                           "state": "predict_cli_webcam"})

            cv2.imshow('Predict', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    cap.release(); cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', help='Path to image to predict')
    parser.add_argument('--webcam', action='store_true', help='Run webcam live prediction')
    args = parser.parse_args()

    model_path = Path('models') / 'lip_reading_model.h5'
    if not model_path.exists():
        print('Model not found. Train it first with train_model.py')
        return
    model = load_model(str(model_path))

    if args.image:
        run_image(model, args.image)
    elif args.webcam:
        run_webcam(model)
    else:
        print('Specify --image PATH or --webcam')


if __name__ == '__main__':
    main()
