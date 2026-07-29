# LipNet GRID Lip Reading

AI-powered lip reading system using TensorFlow, MediaPipe, OpenCV, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Live-red)
![License](https://img.shields.io/badge/License-MIT-green)

## Features

- 🎥 Live webcam lip reading
- 📹 Video upload with live captions
- 🧠 LipNet inference
- 👄 MediaPipe mouth detection
- 📊 Training dashboard
- 📈 Metrics visualization
- 🤖 Custom classifier training
- 📝 KenLM sentence decoding

---# Live Lip Reading Demo

Run the Streamlit showcase from this folder:

```powershell
.\venv\Scripts\streamlit.exe run app\streamlitapp.py
```

## What the demo includes

- Browser live-camera mode with MediaPipe mouth detection and a visible mouth crop.
- Pretrained GRID LipNet sentence decoding from a rolling 75-frame mouth sequence.
- Optional ground-truth WER and a session confidence / prediction dashboard.
- A **Collect & train** page: save detected mouth crops under any letter or word label, train a custom live classifier, then see its prediction in the camera feed.
- A saved training-vs-validation accuracy graph at `models/training_accuracy.png`.
- `pyctcdecode` prefix-beam decoding and uploaded-video subtitle MP4 export.

## Make a custom letter / word classifier

1. In **Collect & train**, enter a label such as `a`, `hello`, or `yes` and save varied camera captures. Capture at least 100 samples per label, with different head angles and lighting.
2. Repeat for two or more labels.
3. Train from this folder:

```powershell
.\venv\Scripts\python.exe train_model.py --epochs 20
```

This produces `models/mouth_label_classifier.keras`, its label map, and an accuracy graph. Restart the app after training to load the new model.

Lip movements alone cannot reliably distinguish every English letter (many letters look identical when spoken), so the custom classifier is intended for a practical set of chosen letters/short words rather than an unsupported claim of 1,000+ individually accurate English labels.

## Hugging Face lip-reading data

The project includes `download_hf_metadata.py` for [MultiVSR](https://huggingface.co/datasets/sindhuhegde/multivsr), an English-inclusive lip-reading corpus. It downloads only a selected number of transcript metadata rows, not the approximately 43 GB video archive:

```powershell
.\venv\Scripts\pip.exe install -r requirements.txt
.\venv\Scripts\python.exe download_hf_metadata.py --limit 1000
```

The source corpus requires Hugging Face access/login and separate video preprocessing before it can train LipNet.

## Decoder and camera notes

`pyctcdecode` is installed for prefix-beam decoding. For genuine word-level language-model rescoring, add a KenLM model named `models/grid_lm.arpa` or `models/grid_lm.bin`; the application detects it automatically. A decoder alone cannot guarantee a particular WER improvement.

To build the GRID text corpus after adding GRID alignment files:

```powershell
.\venv\Scripts\python.exe scripts\build_lm_corpus.py
# With KenLM's lmplz installed:
lmplz -o 3 < grid_corpus.txt > models/grid_lm.arpa
```

If the webcam says `NotReadableError: Device in use`, stop camera access in every other browser tab and programs such as Zoom, Teams, or Windows Camera. Then choose **SELECT DEVICE** and start again. Web browsers cannot forcibly release a camera being used by another application.
