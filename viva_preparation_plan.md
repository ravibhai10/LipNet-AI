# Viva Preparation Plan - LipNet Lip Reading Project

## Phase Overview
- [x] Phase 1: Understand the Project (Simple & Technical Explanation)
- [x] Phase 2: Break the Report (Chapter by Chapter Analysis)
- [ ] Phase 3: Project Flow (Complete Flow Diagram)
- [ ] Phase 4: Dataset Analysis
- [ ] Phase 5: Model Architecture (Layer by Layer)
- [ ] Phase 6: Training Details
- [ ] Phase 7: Results Analysis
- [ ] Phase 8: 100+ Viva Questions (Categorized)
- [ ] Phase 9: Cross Questions
- [ ] Phase 10: Seminar Preparation (5/10/15 min)
- [ ] Phase 11: Weaknesses & Critique
- [ ] Phase 12: Final Revision Materials

## Source Files to Analyze
- [x] LipNet.ipynb (Main model architecture & training)
- [x] latest_training_report.html (Training results)
- [x] README.md (Project overview)
- [x] train_model.py (Training script)
- [x] training/sequence_trainer.py (Sequence trainer)
- [x] training/sequence_pipeline.py (Sequence pipeline)
- [x] training/model_builder.py (Model builder)
- [ ] training/dataset.py (Dataset handling)
- [ ] app/streamlitapp.py (Streamlit app)
- [ ] app/sequence_prediction.py (Sequence prediction)
- [ ] app/mouth_detection.py (Mouth detection)
- [ ] pipeline/temporal_ingest.py (Temporal ingestion)
- [ ] pipeline/video_ingest.py (Video ingestion)

## Phase 1 - Understand the Project: COMPLETED

### Simple Explanation (for non-technical audience)
LipNet is an AI system that reads lips from video to recognize spoken words. It uses a camera to track mouth movements, then a deep learning model (3D CNN + BiLSTM) converts the sequence of mouth images into text. The system can work in real-time via webcam or on uploaded videos.

### Technical Explanation (for examiners)
**Two distinct model architectures:**

1. **LipNet 3D (Original GRID Corpus)**: 
   - Input: 75-frame sequences of 46×140 grayscale mouth crops
   - Architecture: 3×Conv3D(128,256,75) + MaxPool3D(1,2,2) → TimeDistributed(Flatten) → 2×BiLSTM(128) + Dropout(0.5) → Dense(41, softmax)
   - Loss: CTC (Connectionist Temporal Classification) for sequence-to-sequence alignment
   - Output: Per-frame character probabilities (75 timesteps × 41 chars)

2. **Custom Sequence Classifier (User-collected word clips)**:
   - Input: Variable-length clips (max 64-75 frames) of 64×64 RGB mouth crops
   - Architecture: Per-frame CNN encoder (3 Conv2D + GAP) → Masking → N×BiLSTM → Dense classifier
   - Supports: cnn_bilstm, conv3d_bilstm, cnn_frame (baseline)
   - Loss: Sparse categorical crossentropy with class weights
   - Output: Word-level classification over user-defined labels

**Key Pipeline Components:**
- MediaPipe face mesh for mouth detection & cropping
- Automated dataset builder (pipeline autobuild) with audio VAD + Whisper transcription
- Streamlit web app with live camera, video upload, collect & train modes
- Training pipeline with mixed precision, XLA, resume, experiment tracking, HTML reports

## Phase 2 - Break the Report (Chapter by Chapter Analysis): COMPLETED

### Training Report Analysis (latest_training_report.html - run_20260802_121818)

**Report Summary:**
- **Run ID:** run_20260802_121818
- **Dataset version:** v_20260802_121815
- **Mode:** custom (user-collected word classifier)
- **Total epochs:** 5 (3 prior + 2 new)
- **Batch size:** 32
- **Class transfer:** No (resume)

**Dataset Summary:**
- Total samples: 451
- Classes: 10 (clear, hello, help, hi, model, no, please, stop, thanks, yes)
- Balance ratio: 0.012 (min/max class size - highly imbalanced)
- Duplicate %: 69.2%
- Avg mouth size: 140×46px (source pixels)
- Test accuracy: 0.95%
- Macro F1: 0.68%
- Val accuracy: 1.00%

**Train/Val/Test Split:**
- Train: 301 samples (hello: 115, yes: 49, no: 36, model: 30, stop: 25)
- Val: 91 samples (model: 30, hello: 25, yes: 11, no: 8, stop: 5)
- Test: 59 samples (hello: 25, yes: 11, no: 8, stop: 5, thanks: 5)

**Per-Class Metrics:**
| Class | Support | Precision | Recall | F1 | Accuracy |
|-------|---------|-----------|--------|-----|----------|
| clear | 0 | 0.00% | 0.00% | 0.00% | 0.00% |
| hello | 25 | 96% | 92% | 94% | 88.00% |
| help | 2 | 100% | 100% | 100% | 100% |
| hi | 2 | 100% | 100% | 100% | 100% |
| model | 0 | 0.00% | 0.00% | 0.00% | 100% |
| no | 8 | 80% | 100% | 89% | 100% |
| please | 1 | 0.00% | 0.00% | 0.00% | 0.00% |
| stop | 5 | 100% | 100% | 100% | 100% |
| thanks | 5 | 100% | 100% | 100% | 100% |
| yes | 11 | 100% | 100% | 100% | 100% |

**Macro average:** Precision: —, Recall: —, F1: 0.68%

**Training History (Recent Runs):**
- run_20260802_121818: v_20260802_121815, 2026-08-02T12:18:18, Test acc: 0.95%, Macro F1: 0.68%, Mode: resume
- run_20260802_121449: v_20260802_121445, 2026-08-02T12:14:49, Test acc: 0.95%, Macro F1: 0.68%, Mode: transfer

## Phase 3 - Project Flow (Complete Flow Diagram): NEXT

## Next Phase: Phase 3 - Project Flow (Complete Flow Diagram)