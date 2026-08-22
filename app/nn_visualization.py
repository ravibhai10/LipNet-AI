"""
# Demo Visualization Panel
Neural network walkthrough — Feature Transformation Summaries for educational demonstration.
Can be removed entirely after presentation by deleting this file and its import in streamlitapp.py.
"""

from __future__ import annotations

from typing import Any

import streamlit as st


# ──────────────────────────────────────────────────────────────────
# Color palette
# ──────────────────────────────────────────────────────────────────
C = {
    "input_bg":    "#e8f5e9", "input_border":    "#2e7d32", "input_tag": "🟢 Input",
    "op_bg":       "#e3f2fd", "op_border":       "#1565c0", "op_tag":  "🔷 Operation",
    "transform_bg":"#fff3e0", "transform_border":"#e65100", "transform_tag": "🔶 Transformation",
    "output_bg":   "#ede7f6", "output_border":   "#4527a0", "output_tag": "🟣 Output",
    "decoder_bg":  "#fbe9e7", "decoder_border":  "#bf360c", "decoder_tag": "🟠 Decoder",
    "pool_bg":     "#fce4ec", "pool_border":     "#c62828",
    "cat_input":   "input", "cat_conv": "conv", "cat_pool": "pool",
    "cat_flatten": "flatten", "cat_lstm": "lstm", "cat_dense": "dense",
    "cat_decoder": "decoder", "cat_output": "output",
}

CATEGORY_COLORS = {
    "input":{"bg":"#e8f5e9","border":"#2e7d32","icon":"🟢","label":"Input"},
    "conv":{"bg":"#e3f2fd","border":"#1565c0","icon":"🔷","label":"Convolution"},
    "pool":{"bg":"#fce4ec","border":"#c62828","icon":"🔽","label":"Pooling"},
    "flatten":{"bg":"#f3e5f5","border":"#6a1b9a","icon":"📐","label":"Flatten"},
    "lstm":{"bg":"#ede7f6","border":"#4527a0","icon":"🟣","label":"LSTM"},
    "dense":{"bg":"#fff3e0","border":"#e65100","icon":"🔶","label":"Dense"},
    "decoder":{"bg":"#fbe9e7","border":"#bf360c","icon":"🟠","label":"Decoder"},
    "output":{"bg":"#e8f5e9","border":"#1b5e20","icon":"✅","label":"Output"},
}

# ──────────────────────────────────────────────────────────────────
# Step definitions  (15 layers)
# ──────────────────────────────────────────────────────────────────
NN_STEPS: list[dict[str, Any]] = [

    # ═══════════════════════════════════════════════
    # STEP 1  –  Input Video
    # ═══════════════════════════════════════════════
    {
        "step": 1,
        "category": "input",
        "layer_name": "Input Video",
        "input_tensor": {
            "shape": "(75, 46, 140, 1)",
            "meaning": {
                "time":     "75 frames (≈3 seconds at 25 fps)",
                "height":   "46 pixels – mouth crop height",
                "width":    "140 pixels – mouth crop width",
                "channels": "1 (grayscale — single intensity channel)",
            },
        },
        "parameters": {
            "Source": "Uploaded video or GRID dataset .mpg file",
            "Preprocessing": "MediaPipe face landmarking → mouth crop → resize to 140×46",
            "Frame count": "75 (uniformly sampled from source video)",
            "Color space": "Grayscale (RGB → luminance)",
        },
        "output_tensor": {
            "shape": "(75, 46, 140, 1)",
            "meaning": {
                "time":     "75 frames — preserved",
                "height":   "46 pixels — preserved",
                "width":    "140 pixels — preserved",
                "channels": "1 grayscale — preserved",
            },
        },
        "transformation": {
            "time":     {"from": "Raw video", "to": "75 fixed frames", "symbol": "→"},
            "height":   {"from": "Variable",  "to": "46 px",           "symbol": "→"},
            "width":    {"from": "Variable",  "to": "140 px",          "symbol": "→"},
            "channels": {"from": "RGB (3)",   "to": "Grayscale (1)",   "symbol": "→"},
        },
        "math_reason": "Uniform temporal sampling: tf.linspace(0, N-1, 75) selects 75 evenly-spaced frames from the source video regardless of its original length. Each frame is cropped to the MediaPipe mouth bounding box and resized to 140×46.",
        "learned_info": "No learning occurs at this stage. This is a deterministic preprocessing pipeline that standardizes arbitrary video input into a fixed-size tensor the network can consume.",
        "purpose": "Convert arbitrary-length, full-face video into a fixed-size 4D tensor (T×H×W×C) so the convolutional stack can process every mouth video identically. Standardization is critical for batch processing and model convergence.",
        "key_takeaway": "Raw video → 75 uniform grayscale mouth crops of size 46×140 — a fixed input tensor ready for 3D convolution.",
    },

    # ═══════════════════════════════════════════════
    # STEP 2  –  Conv3D Block 1
    # ═══════════════════════════════════════════════
    {
        "step": 2,
        "category": "conv",
        "layer_name": "Conv3D Block 1",
        "input_tensor": {
            "shape": "(75, 46, 140, 1)",
            "meaning": {
                "time":     "75 frames — temporal sequence length",
                "height":   "46 pixels — mouth crop height",
                "width":    "140 pixels — mouth crop width",
                "channels": "1 — single grayscale intensity channel",
            },
        },
        "parameters": {
            "Layer type": "Conv3D",
            "Filters": "128",
            "Kernel size": "3 × 3 × 3 (temporal × height × width)",
            "Padding": "Same (output spatial dims = input spatial dims)",
            "Activation": "ReLU (f(x) = max(0, x))",
            "Strides": "(1, 1, 1)",
        },
        "output_tensor": {
            "shape": "(75, 46, 140, 128)",
            "meaning": {
                "time":     "75 frames — preserved (padding=same, stride=1)",
                "height":   "46 pixels — preserved",
                "width":    "140 pixels — preserved",
                "channels": "128 feature maps — learned filters",
            },
        },
        "transformation": {
            "time":     {"from": "75", "to": "75", "symbol": "→", "note": "No change"},
            "height":   {"from": "46", "to": "46", "symbol": "→", "note": "No change"},
            "width":    {"from": "140","to": "140","symbol": "→", "note": "No change"},
            "channels": {"from": "1",  "to": "128","symbol": "→", "note": "+127 learned feature maps"},
        },
        "math_reason": "With Same padding and unit stride, the convolution output size equals the input size: O = (I − K + 2P) / S + 1 = (I − 3 + 2) / 1 + 1 = I. The 128 filters each produce one feature map, expanding the channel dimension from 1 → 128.",
        "learned_info": "Each of the 128 filters learns a distinct low-level spatiotemporal pattern: horizontal lip edges, vertical mouth contours, corner shapes, teeth boundaries, and how these features evolve across consecutive frames.",
        "purpose": "Transform raw grayscale pixels into a rich set of learned visual features. The 3D kernel (time×height×width) jointly captures spatial structure and temporal motion from the very first layer — unlike 2D CNNs that treat each frame independently.",
        "key_takeaway": "1 grayscale channel → 128 learned feature maps. Spatial size unchanged (padding='same'). The network now 'sees' 128 different lip attributes instead of raw brightness values.",
    },

    # ═══════════════════════════════════════════════
    # STEP 3  –  MaxPool3D
    # ═══════════════════════════════════════════════
    {
        "step": 3,
        "category": "pool",
        "layer_name": "MaxPool3D",
        "input_tensor": {
            "shape": "(75, 46, 140, 128)",
            "meaning": {
                "time":     "75 frames",
                "height":   "46 pixels",
                "width":    "140 pixels",
                "channels": "128 feature maps",
            },
        },
        "parameters": {
            "Layer type": "MaxPool3D",
            "Pool size": "(1, 2, 2) — (temporal, height, width)",
            "Strides": "(1, 2, 2) — matches pool size",
            "Operation": "Sliding window — take maximum value in each window",
        },
        "output_tensor": {
            "shape": "(75, 23, 70, 128)",
            "meaning": {
                "time":     "75 frames — preserved (pool size = 1 along time)",
                "height":   "23 pixels — halved",
                "width":    "70 pixels — halved",
                "channels": "128 feature maps — preserved",
            },
        },
        "transformation": {
            "time":     {"from": "75",  "to": "75",  "symbol": "→", "note": "Preserved (pool=1)"},
            "height":   {"from": "46",  "to": "23",  "symbol": "→", "note": "Halved (pool=2, stride=2)"},
            "width":    {"from": "140", "to": "70",  "symbol": "→", "note": "Halved (pool=2, stride=2)"},
            "channels": {"from": "128", "to": "128", "symbol": "→", "note": "No change"},
        },
        "math_reason": "MaxPool3D with pool size (1,2,2) and stride (1,2,2) halves the spatial dimensions: H_out = floor((46 − 2) / 2 + 1) = 23, W_out = floor((140 − 2) / 2 + 1) = 70. The temporal dimension is unchanged because pool_size[0] = 1.",
        "learned_info": "Spatial downsampling discards precise pixel positions while preserving the presence of learned features. The 'where' information becomes coarser, but the 'what' (which features are active) is retained. The maximum operation selects the strongest activation in each 2×2 region.",
        "purpose": "Reduce spatial dimensionality to lower computation in subsequent layers while keeping temporal resolution intact. Pooling also provides a small translation invariance — small mouth shifts don't change the pooled output.",
        "key_takeaway": "Spatial map shrinks 2× (46→23, 140→70) but time and channels stay untouched. Computation is halved; temporal detail is fully preserved.",
    },

    # ═══════════════════════════════════════════════
    # STEP 4  –  Conv3D Block 2
    # ═══════════════════════════════════════════════
    {
        "step": 4,
        "category": "conv",
        "layer_name": "Conv3D Block 2",
        "input_tensor": {
            "shape": "(75, 23, 70, 128)",
            "meaning": {
                "time":     "75 frames",
                "height":   "23 pixels — spatially reduced",
                "width":    "70 pixels — spatially reduced",
                "channels": "128 feature maps from previous layer",
            },
        },
        "parameters": {
            "Layer type": "Conv3D",
            "Filters": "256",
            "Kernel size": "3 × 3 × 3",
            "Padding": "Same",
            "Activation": "ReLU",
            "Strides": "(1, 1, 1)",
        },
        "output_tensor": {
            "shape": "(75, 23, 70, 256)",
            "meaning": {
                "time":     "75 frames — preserved",
                "height":   "23 pixels — preserved",
                "width":    "70 pixels — preserved",
                "channels": "256 feature maps — deeper representation",
            },
        },
        "transformation": {
            "time":     {"from": "75",  "to": "75",  "symbol": "→", "note": "No change"},
            "height":   {"from": "23",  "to": "23",  "symbol": "→", "note": "No change"},
            "width":    {"from": "70",  "to": "70",  "symbol": "→", "note": "No change"},
            "channels": {"from": "128", "to": "256", "symbol": "→", "note": "Feature depth doubled"},
        },
        "math_reason": "Same padding and unit stride preserve spatial/temporal sizes. The 256 filters each combine all 128 input channels through learned 3×3×3 kernels, producing 256 output feature maps. Parameter count = 3×3×3×128×256 + 256 ≈ 884,992 learnable weights.",
        "learned_info": "This layer learns mid-level spatiotemporal features by combining the 128 low-level edge/motion patterns from Block 1. Typical learned patterns include lip shapes (rounded, spread, pressed), phoneme-specific mouth configurations, and short temporal transitions between visemes.",
        "purpose": "Increase representational capacity (128→256 features) after spatial downsampling. The higher feature count compensates for the reduced spatial resolution, allowing the network to build increasingly abstract visual concepts.",
        "key_takeaway": "Feature maps double from 128 → 256 while spatial size stays at 23×70. The network now represents mid-level lip-reading features at double the conceptual depth.",
    },

    # ═══════════════════════════════════════════════
    # STEP 5  –  MaxPool3D
    # ═══════════════════════════════════════════════
    {
        "step": 5,
        "category": "pool",
        "layer_name": "MaxPool3D",
        "input_tensor": {
            "shape": "(75, 23, 70, 256)",
            "meaning": {
                "time":     "75 frames",
                "height":   "23 pixels",
                "width":    "70 pixels",
                "channels": "256 feature maps",
            },
        },
        "parameters": {
            "Layer type": "MaxPool3D",
            "Pool size": "(1, 2, 2)",
            "Strides": "(1, 2, 2)",
            "Operation": "Max over 2×2 spatial window per channel per time step",
        },
        "output_tensor": {
            "shape": "(75, 11, 35, 256)",
            "meaning": {
                "time":     "75 frames — preserved",
                "height":   "11 pixels — quarter of original 46",
                "width":    "35 pixels — quarter of original 140",
                "channels": "256 feature maps — preserved",
            },
        },
        "transformation": {
            "time":     {"from": "75",  "to": "75",  "symbol": "→", "note": "Preserved"},
            "height":   {"from": "23",  "to": "11",  "symbol": "→", "note": "23 → 11 (≈½)"},
            "width":    {"from": "70",  "to": "35",  "symbol": "→", "note": "70 → 35 (≈½)"},
            "channels": {"from": "256", "to": "256", "symbol": "→", "note": "No change"},
        },
        "math_reason": "H_out = (23 − 2) / 2 + 1 = 11 (integer division). W_out = (70 − 2) / 2 + 1 = 35. After two pooling layers, the original 46×140 spatial map has been reduced to 11×35 — a 16× reduction in spatial area.",
        "learned_info": "At 11×35 resolution each 'pixel' covers a much larger region of the original mouth. The network has shifted from fine-grained spatial analysis to a more holistic view — it 'sees' the whole mouth rather than individual pixels.",
        "purpose": "Aggressively compress spatial information so subsequent layers focus on temporal dynamics. By step 5 the network has spent most of its spatial 'budget' — the remaining layers primarily model how features change over time.",
        "key_takeaway": "Spatial resolution at 11×35 (≈¼ of original). The network transitions from 'where in the mouth' to 'what lip movement pattern across time'.",
    },

    # ═══════════════════════════════════════════════
    # STEP 6  –  Conv3D Block 3
    # ═══════════════════════════════════════════════
    {
        "step": 6,
        "category": "conv",
        "layer_name": "Conv3D Block 3",
        "input_tensor": {
            "shape": "(75, 11, 35, 256)",
            "meaning": {
                "time":     "75 frames",
                "height":   "11 pixels — heavily downsampled",
                "width":    "35 pixels — heavily downsampled",
                "channels": "256 feature maps — highest depth so far",
            },
        },
        "parameters": {
            "Layer type": "Conv3D",
            "Filters": "75",
            "Kernel size": "3 × 3 × 3",
            "Padding": "Same",
            "Activation": "ReLU",
        },
        "output_tensor": {
            "shape": "(75, 11, 35, 75)",
            "meaning": {
                "time":     "75 frames — preserved",
                "height":   "11 pixels — preserved",
                "width":    "35 pixels — preserved",
                "channels": "75 feature maps — bottleneck compression",
            },
        },
        "transformation": {
            "time":     {"from": "75",  "to": "75",  "symbol": "→", "note": "No change"},
            "height":   {"from": "11",  "to": "11",  "symbol": "→", "note": "No change"},
            "width":    {"from": "35",  "to": "35",  "symbol": "→", "note": "No change"},
            "channels": {"from": "256", "to": "75",  "symbol": "→", "note": "Bottleneck: 256 → 75"},
        },
        "math_reason": "The channel dimension is reduced from 256 to 75, compressing the feature representation by 70.6%. This is an information bottleneck: 75 feature maps must encode all the visual information needed for lip reading, discarding redundant or irrelevant features.",
        "learned_info": "The 75 output channels represent a distilled, compact encoding of visual lip movements. Each channel captures a specific high-level attribute — mouth openness, lip rounding, tongue visibility, teeth parting, and how these evolve over short time windows.",
        "purpose": "Compress the rich 256-channel representation into a compact 75-channel code before temporal modeling. This bottleneck forces the network to retain only the most discriminative features for character prediction, improving generalization and reducing overfitting.",
        "key_takeaway": "Bottleneck layer: 256 → 75 feature maps. The network distills all visual information into a compact 75-dimensional spatiotemporal encoding per frame.",
    },

    # ═══════════════════════════════════════════════
    # STEP 7  –  MaxPool3D
    # ═══════════════════════════════════════════════
    {
        "step": 7,
        "category": "pool",
        "layer_name": "MaxPool3D",
        "input_tensor": {
            "shape": "(75, 11, 35, 75)",
            "meaning": {
                "time":     "75 frames",
                "height":   "11 pixels",
                "width":    "35 pixels",
                "channels": "75 compact feature maps",
            },
        },
        "parameters": {
            "Layer type": "MaxPool3D",
            "Pool size": "(1, 2, 2)",
            "Strides": "(1, 2, 2)",
            "Operation": "Spatial max pooling (time preserved)",
        },
        "output_tensor": {
            "shape": "(75, 5, 17, 75)",
            "meaning": {
                "time":     "75 frames — preserved",
                "height":   "5 pixels — minimal spatial resolution",
                "width":    "17 pixels — minimal spatial resolution",
                "channels": "75 feature maps — preserved",
            },
        },
        "transformation": {
            "time":     {"from": "75",  "to": "75",  "symbol": "→", "note": "Preserved"},
            "height":   {"from": "11",  "to": "5",   "symbol": "→", "note": "11 → 5"},
            "width":    {"from": "35",  "to": "17",  "symbol": "→", "note": "35 → 17"},
            "channels": {"from": "75",  "to": "75",  "symbol": "→", "note": "No change"},
        },
        "math_reason": "H_out = (11 − 2) / 2 + 1 = 5. W_out = (35 − 2) / 2 + 1 = 17. After three pooling operations, the original mouth crop has been reduced from 46×140 to 5×17 — a spatial compression factor of ≈75× in area.",
        "learned_info": "At 5×17 pixels each spatial unit represents a large mouth region. Individual pixels no longer correspond to small image details; instead they encode high-level semantic information like 'lips are closing' or 'tongue is near the palate'.",
        "purpose": "Final spatial pooling before temporal modeling. The near-total spatial compression forces the network to rely almost exclusively on temporal patterns for prediction — exactly what a lip-reading system should do.",
        "key_takeaway": "Spatial dimensions at absolute minimum: 5 × 17 pixels per frame. All remaining representation is about temporal lip movement patterns, not pixel locations.",
    },

    # ═══════════════════════════════════════════════
    # STEP 8  –  TimeDistributed Flatten
    # ═══════════════════════════════════════════════
    {
        "step": 8,
        "category": "flatten",
        "layer_name": "TimeDistributed Flatten",
        "input_tensor": {
            "shape": "(75, 5, 17, 75)",
            "meaning": {
                "time":     "75 frames",
                "height":   "5 pixels — final spatial height",
                "width":    "17 pixels — final spatial width",
                "channels": "75 — bottleneck feature maps",
            },
        },
        "parameters": {
            "Layer type": "TimeDistributed(Flatten)",
            "Operation": "Each of the 75 time steps independently flatten 5×17×75 into a 6375-element vector",
            "Output shape per frame": "6375 (= 5 × 17 × 75)",
        },
        "output_tensor": {
            "shape": "(75, 6375)",
            "meaning": {
                "time":     "75 frames — preserved",
                "features": "6375 flattened features per frame (5×17×75)",
            },
        },
        "transformation": {
            "time":     {"from": "75",                        "to": "75",                   "symbol": "→", "note": "Preserved"},
            "features": {"from": "5 × 17 × 75 (3D per frame)", "to": "6375 (1D per frame)", "symbol": "→", "note": "5 × 17 × 75 = 6375"},
        },
        "math_reason": "The Flatten operation reshapes the 3D tensor (5×17×75) per time step into a 1D vector of length 5 × 17 × 75 = 6375. TimeDistributed applies this independently to each of the 75 frames, producing a 2D output of shape (75, 6375).",
        "learned_info": "No new features are learned — this is a pure reshape. It's the bridge between convolutional visual processing (4D tensors) and recurrent temporal processing (2D sequences).",
        "purpose": "Convert the 4D (time×height×width×channels) representation into a 2D (time×features) sequence that LSTM layers can process. LSTMs expect input of shape (batch, timesteps, features), and the flatten operation produces exactly this format.",
        "key_takeaway": "Bridge operation: (75, 5, 17, 75) → (75, 6375). Each of the 75 frames becomes a single 6375-element feature vector for the LSTM to process in sequence.",
    },

    # ═══════════════════════════════════════════════
    # STEP 9  –  Bidirectional LSTM Layer 1
    # ═══════════════════════════════════════════════
    {
        "step": 9,
        "category": "lstm",
        "layer_name": "Bidirectional LSTM Layer 1",
        "input_tensor": {
            "shape": "(75, 6375)",
            "meaning": {
                "time":     "75 frames — sequence length",
                "features": "6375 — flattened visual features per frame",
            },
        },
        "parameters": {
            "Layer type": "Bidirectional(LSTM)",
            "Units": "128 (per direction) → 256 total (concatenated)",
            "return_sequences": "True (output at every time step)",
            "Kernel initializer": "Orthogonal",
            "Dropout": "0.5 (applied after this layer)",
            "Processing": "Forward pass: frame 1 → 75. Backward pass: frame 75 → 1.",
        },
        "output_tensor": {
            "shape": "(75, 256)",
            "meaning": {
                "time":     "75 frames — preserved (return_sequences=True)",
                "features": "256 — concatenated forward (128) + backward (128) hidden states",
            },
        },
        "transformation": {
            "time":     {"from": "75",    "to": "75",   "symbol": "→", "note": "Preserved"},
            "features": {"from": "6375",  "to": "256",  "symbol": "→", "note": "6375 → 256 (97% compression)"},
        },
        "math_reason": "At each time step t, the LSTM computes hidden state h_t = f(W·[h_{t-1}, x_t] + b) using input, forget, output, and candidate gates. Bidirectional concatenates the forward hidden state (128-dim) and backward hidden state (128-dim) to produce a 256-dim output per time step. Total parameters ≈ 4 × (6375 + 128 + 1) × 128 × 2 ≈ 6.7 million.",
        "learned_info": "The LSTM learns which visual features (from the 6375-dim input) are relevant for predicting characters at each time step. The bidirectional context means each frame's encoding is informed by both earlier and later frames — crucial for recognizing co-articulated lip movements where a phoneme's appearance depends on adjacent phonemes.",
        "purpose": "Model the temporal dynamics of lip movements over the 75-frame sequence. Unlike convolutional layers that process local time windows, the LSTM can capture long-range dependencies — the beginning of a word influences how its end is interpreted.",
        "key_takeaway": "First temporal reasoning layer. 6375 visual features per frame → 256-dimensional temporal encoding. Each frame now 'knows' about the frames before and after it.",
    },

    # ═══════════════════════════════════════════════
    # STEP 10 –  Bidirectional LSTM Layer 2
    # ═══════════════════════════════════════════════
    {
        "step": 10,
        "category": "lstm",
        "layer_name": "Bidirectional LSTM Layer 2",
        "input_tensor": {
            "shape": "(75, 256)",
            "meaning": {
                "time":     "75 frames — sequence length",
                "features": "256 — temporal encoding from first BiLSTM",
            },
        },
        "parameters": {
            "Layer type": "Bidirectional(LSTM)",
            "Units": "128 (per direction) → 256 total (concatenated)",
            "return_sequences": "True",
            "Kernel initializer": "Orthogonal",
            "Dropout": "0.5",
        },
        "output_tensor": {
            "shape": "(75, 256)",
            "meaning": {
                "time":     "75 frames — preserved",
                "features": "256 — higher-level temporal abstraction",
            },
        },
        "transformation": {
            "time":     {"from": "75",  "to": "75",  "symbol": "→", "note": "Preserved"},
            "features": {"from": "256", "to": "256", "symbol": "→", "note": "Same dimension, deeper representation"},
        },
        "math_reason": "The second BiLSTM processes the 256-dim output of the first BiLSTM. While the dimension stays the same (256), the representation is more abstract because it builds on temporally-aware features rather than raw visual features. Parameters ≈ 4 × (256 + 128 + 1) × 128 × 2 ≈ 394,240.",
        "learned_info": "Stacked LSTMs learn hierarchical temporal abstractions. The first layer captures phoneme-level dynamics (how the mouth moves for individual sounds), while the second layer captures word-level dynamics (how phonemes sequence into words). This hierarchy mirrors the structure of spoken language itself.",
        "purpose": "Add depth to temporal modeling. A single LSTM layer may miss complex language patterns; stacking a second layer on the same dimensionality lets the network learn 'temporal features of temporal features' — analogous to how deeper ConvNets learn spatial features of spatial features.",
        "key_takeaway": "Second temporal reasoning layer. Same 256-dimension size but deeper abstraction: phoneme patterns → word patterns. Dropout (0.5) prevents the 394K parameters from overfitting.",
    },

    # ═══════════════════════════════════════════════
    # STEP 11 –  Dense Layer
    # ═══════════════════════════════════════════════
    {
        "step": 11,
        "category": "dense",
        "layer_name": "Dense Layer (Logits)",
        "input_tensor": {
            "shape": "(75, 256)",
            "meaning": {
                "time":     "75 frames",
                "features": "256 — temporal encoding from stacked BiLSTMs",
            },
        },
        "parameters": {
            "Layer type": "Dense (fully connected)",
            "Units": "41 (vocabulary size)",
            "Kernel initializer": "he_normal",
            "Activation": "Linear (raw scores, called 'logits')",
        },
        "output_tensor": {
            "shape": "(75, 41)",
            "meaning": {
                "time":     "75 frames — preserved",
                "vocab":    "41 character scores per frame (a–z + space + ' + ?! + digits + CTC blank)",
            },
        },
        "transformation": {
            "time":     {"from": "75",  "to": "75",  "symbol": "→", "note": "Preserved"},
            "features": {"from": "256", "to": "41",  "symbol": "→", "note": "256 → 41 character classes"},
        },
        "math_reason": "Each of the 75 time steps applies an independent linear transformation: y_t = W × h_t + b, where W ∈ ℝ^{256×41} and b ∈ ℝ^{41}. Every frame produces a 41-element score vector. The same W and b are shared across all 75 time steps (weight tying). Parameters = 256 × 41 + 41 = 10,537.",
        "learned_info": "The dense layer maps the 256-dim temporal encoding to the 41-dim character vocabulary. Each of the 41 output units learns to activate for specific characters when the corresponding lip movement pattern is present at that time step.",
        "purpose": "Project the learned temporal representation into the output vocabulary space. This is the classification head — its 41 scores per frame represent 'how much the model thinks character X is being spoken at frame Y'.",
        "key_takeaway": "Classification head: 256-dim temporal encoding → 41 character scores per frame. Each of the 75 frames gets a 'probability-like' score for each of 41 possible characters.",
    },

    # ═══════════════════════════════════════════════
    # STEP 12 –  Softmax
    # ═══════════════════════════════════════════════
    {
        "step": 12,
        "category": "dense",
        "layer_name": "Softmax Normalization",
        "input_tensor": {
            "shape": "(75, 41)",
            "meaning": {
                "time":     "75 frames",
                "logits":   "41 raw character scores per frame (unbounded, can be negative)",
            },
        },
        "parameters": {
            "Operation": "Softmax activation applied per time step",
            "Formula": "p(c|t) = exp(z_c) / Σ_{j=1}^{41} exp(z_j) for each frame t",
            "Output range": "(0, 1) — values sum to 1.0 per time step",
        },
        "output_tensor": {
            "shape": "(75, 41)",
            "meaning": {
                "time":         "75 frames",
                "probabilities":"41 character probabilities per frame (sum = 1.0)",
            },
        },
        "transformation": {
            "time":     {"from": "75",  "to": "75",  "symbol": "→", "note": "Preserved"},
            "values":   {"from": "Raw logits (−∞, +∞)", "to": "Probabilities (0, 1)", "symbol": "→", "note": "Sum = 1.0 per time step"},
        },
        "math_reason": "Softmax exponentiates each logit and normalizes by the sum of all exponentials: p(c) = e^{z_c} / Σ_j e^{z_j}. The exponential ensures positive values; the division ensures they sum to 1. The operation is monotonic — the highest logit becomes the highest probability.",
        "learned_info": "No learned parameters — softmax is a fixed normalization. It converts the model's raw confidence into interpretable probabilities. After softmax, the per-frame output is a valid categorical distribution over the 41-character vocabulary.",
        "purpose": "Transform unbounded logit scores into a proper probability distribution. This is essential for CTC decoding, which needs probabilities to compute the likelihood of different alignment paths between frames and output characters.",
        "key_takeaway": "Raw scores → valid probabilities. Same shape (75×41) but values now lie in (0,1) and sum to 1 per frame. Ready for CTC decoding.",
    },

    # ═══════════════════════════════════════════════
    # STEP 13 –  CTC Decoder
    # ═══════════════════════════════════════════════
    {
        "step": 13,
        "category": "decoder",
        "layer_name": "CTC Decoder",
        "input_tensor": {
            "shape": "(75, 41)",
            "meaning": {
                "time":         "75 frames",
                "probabilities":"41 character probabilities per time step",
            },
        },
        "parameters": {
            "Algorithm": "CTC (Connectionist Temporal Classification)",
            "Blank token": "Index 40 (last of the 41 outputs)",
            "Collapse rule": "Merge consecutive identical characters, then remove blanks",
            "Example": "[a, a, Ø, a, Ø, b, b, b, Ø] → 'aab' → 'ab'",
        },
        "output_tensor": {
            "shape": "Variable-length text",
            "meaning": {
                "text": "Decoded character sequence (length ≤ 75)",
            },
        },
        "transformation": {
            "shape":    {"from": "(75, 41) probability matrix", "to": "Variable-length string", "symbol": "→", "note": "Aligned decoding"},
            "content":  {"from": "Frame-wise probabilities",   "to": "Collapsed text",          "symbol": "→", "note": "Blanks + repeats removed"},
        },
        "math_reason": "CTC sums over all possible alignments between the 75-frame input and the target character sequence using dynamic programming. The probability of a path π is P(π|X) = Π_{t=1}^{75} p(π_t | X_t). The final prediction is argmax_{text} Σ_{path∈alignments(text)} P(path|X).",
        "learned_info": "CTC solves the 'alignment problem' — we don't know which frame corresponds to which character. A spoken word like 'bin' spans multiple frames per phoneme, and CTC automatically learns the best alignment during training by marginalizing over all possible frame-to-character mappings.",
        "purpose": "Convert the per-frame probability matrix into a variable-length character sequence. This is essential because spoken sentences have different lengths — a 5-word sentence and a 2-word sentence both produce 75 frame outputs, and CTC maps them to their correct lengths.",
        "key_takeaway": "75 frames × 41 characters → variable-length text. CTC solves the frame-to-character alignment problem by collapsing blank-separated repeats into a single sequence.",
    },

    # ═══════════════════════════════════════════════
    # STEP 14 –  Beam Search
    # ═══════════════════════════════════════════════
    {
        "step": 14,
        "category": "decoder",
        "layer_name": "Beam Search Decoder",
        "input_tensor": {
            "shape": "CTC output lattice",
            "meaning": {
                "candidates": "Multiple possible character sequences with probabilities",
            },
        },
        "parameters": {
            "Algorithm": "Prefix beam search (pyctcdecode)",
            "Beam width": "25 — keeps top 25 candidate sequences at each step",
            "Language model": "Optional KenLM (grid_lm.arpa) for word-level rescoring",
            "Search strategy": "Beam search — breadth-first with beam-width pruning",
            "Contrast": "Greedy decoding takes the single best character per frame (can miss globally optimal sequence)",
        },
        "output_tensor": {
            "shape": "Single sentence string",
            "meaning": {
                "text": "Highest-scoring character sequence after beam search + optional LM rescoring",
            },
        },
        "transformation": {
            "candidates": {"from": "25 candidate sequences at each step", "to": "1 final sentence", "symbol": "→", "note": "Beam pruning"},
            "probability":{"from": "Per-frame local probabilities",        "to": "Global sequence score", "symbol": "→", "note": "Sentence-level optimum"},
        },
        "math_reason": "At each decoding step t, beam search maintains the top-B (25) candidate sequences by cumulative probability. New characters are appended to each candidate, probabilities are recomputed, and only the top-B survive. An optional language model adds log P_LM(text) to the acoustic score: score = log P_CTC(text|video) + λ × log P_LM(text).",
        "learned_info": "Beam search explores the search space more broadly than greedy decoding. A character that isn't the single best at its frame might lead to a better overall sentence — beam search can find these globally optimal sequences that greedy decoding misses.",
        "purpose": "Find the most likely character sequence overall, not just the sequence of most-likely-per-frame characters. With beam width 25, the decoder considers 25 alternative hypotheses at each step and picks the globally best one.",
        "key_takeaway": "Greedy → global search. Beam width 25 examines 25 alternative decodings in parallel. Optional language model rescoring boosts sentence-level fluency.",
    },

    # ═══════════════════════════════════════════════
    # STEP 15 –  Final Prediction
    # ═══════════════════════════════════════════════
    {
        "step": 15,
        "category": "output",
        "layer_name": "Final Prediction",
        "input_tensor": {
            "shape": "Beam search output",
            "meaning": {
                "sentence": "The highest-scoring character sequence from beam search",
            },
        },
        "parameters": {
            "Output format": "Human-readable sentence string",
            "Confidence": "CTC beam probability (exp of log-probability)",
            "Display": "Predicted text + confidence % + optional TTS audio + subtitled video",
        },
        "output_tensor": {
            "shape": "Displayed to user",
            "meaning": {
                "text":       "Final lip-reading prediction",
                "confidence": "Model's confidence score (0–100%)",
                "video":      "Original video with burned-in subtitle",
            },
        },
        "transformation": {
            "internal": {"from": "Tensor (75, 41) probability matrix", "to": "User-facing text + metrics", "symbol": "→", "note": "Full decoding pipeline complete"},
        },
        "math_reason": "The entire LipNet pipeline reduces to: video → mouth crops → Conv3D features → temporal LSTM encoding → character probabilities → decoded text. The confidence is P(text|video) = max over CTC paths, normalized to [0,1] via exponentiation.",
        "learned_info": "The final output integrates all processing stages. The model has transformed 75 raw mouth frames into a linguistically meaningful sentence, demonstrating end-to-end visual speech recognition from pixels to text.",
        "purpose": "Present the lip-reading result to the user in a clear, actionable format. The confidence score helps users calibrate trust, and optional features (TTS, subtitles) make the prediction accessible and verifiable.",
        "key_takeaway": "Complete pipeline: video pixels → spoken sentence. The end-to-end model transforms a 75-frame mouth video directly into readable text without any intermediate manual feature extraction.",
    },
]


# ──────────────────────────────────────────────────────────────────
# CSS
# ──────────────────────────────────────────────────────────────────
def _inject_css() -> None:
    st.markdown("""
    <style>
    /* ── Demo Visualization Panel styles ── */
    .nn-section { margin: 1rem 0; }
    .nn-flow-arrow { text-align: center; font-size: 1.6rem; padding: 0.2rem 0; opacity: 0.5; }
    .nn-box { border-radius: 10px; padding: 0.8rem 1rem; margin: 0.4rem 0; border-left: 5px solid; }
    .nn-box-title { font-weight: 700; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 0.3rem; }
    .nn-shape { font-family: 'Courier New', Courier, monospace; font-size: 1.2rem; font-weight: 700; }
    .nn-dim-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.2rem 1rem; font-size: 0.88rem; }
    .nn-dim-key { opacity: 0.6; }
    .nn-dim-val { font-weight: 500; }
    .nn-compact-table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
    .nn-compact-table td { padding: 0.25rem 0.5rem; }
    .nn-compact-table tr td:first-child { font-weight: 500; opacity: 0.7; width: 120px; }
    .nn-section-header { font-size: 1.05rem; font-weight: 700; margin: 0.5rem 0 0.3rem 0; padding-bottom: 0.2rem; border-bottom: 2px solid #ddd; }
    .nn-key-takeaway { font-size: 0.95rem; font-weight: 600; padding: 0.5rem 0.8rem; border-radius: 8px; margin: 0.3rem 0; }
    @keyframes nnFadeIn { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
    .nn-fade-in { animation: nnFadeIn 0.35s ease-out forwards; }
    </style>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────
# Rendering
# ──────────────────────────────────────────────────────────────────
def _dim_line(key: str, val: str) -> str:
    return f'<tr><td style="opacity:0.6;">{key}</td><td style="font-weight:500;">{val}</td></tr>'

def _render_step(step: dict[str, Any], index: int) -> None:
    cat = step["category"]
    cc = CATEGORY_COLORS.get(cat, CATEGORY_COLORS["conv"])
    delay = index * 0.08

    layer_name = step["layer_name"]
    inp = step["input_tensor"]
    outp = step["output_tensor"]
    params = step.get("parameters", {})
    trans = step.get("transformation", {})
    math = step.get("math_reason", "")
    learned = step.get("learned_info", "")
    purpose = step.get("purpose", "")
    kt = step.get("key_takeaway", "")

    # ── Section wrapper ──
    st.markdown(
        f'<div class="nn-fade-in" style="animation-delay:{delay}s;">',
        unsafe_allow_html=True,
    )

    # ── Layer header ──
    cat_tag = f'{cc["icon"]} {cc["label"]}'
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:0.6rem;margin-bottom:0.3rem;">'
        f'<span style="display:inline-flex;align-items:center;justify-content:center;'
        f'width:30px;height:30px;border-radius:50%;background:{cc["border"]};'
        f'color:#fff;font-weight:700;font-size:0.85rem;flex-shrink:0;">{step["step"]}</span>'
        f'<span style="font-size:1.15rem;font-weight:700;">{cc["icon"]} {layer_name}</span>'
        f'<span style="font-size:0.7rem;font-weight:600;padding:2px 10px;border-radius:20px;'
        f'text-transform:uppercase;letter-spacing:0.5px;background:{cc["border"]}22;color:{cc["border"]};">'
        f'{cat_tag}</span></div>',
        unsafe_allow_html=True,
    )

    # ════════════════════════════════════════════
    # Flow arrow: Input → Operation → Output
    # ════════════════════════════════════════════
    col_in, col_arr1, col_op, col_arr2, col_out = st.columns([3, 0.5, 3, 0.5, 3])
    with col_in:
        st.markdown(
            f'<div class="nn-box" style="background:{C["input_bg"]};border-color:{C["input_border"]};">'
            f'<div class="nn-box-title" style="color:{C["input_border"]};">📥 Input Tensor</div>'
            f'<div class="nn-shape" style="color:{C["input_border"]};">{inp["shape"]}</div>'
            f'<table class="nn-compact-table">'
            + "".join(_dim_line(k, v) for k, v in inp["meaning"].items())
            + '</table></div>',
            unsafe_allow_html=True,
        )
    with col_arr1:
        st.markdown('<div class="nn-flow-arrow">▶</div>', unsafe_allow_html=True)
    with col_op:
        op_lines = "".join(
            f'<tr><td style="opacity:0.6;">{k}</td><td style="font-weight:500;">{v}</td></tr>'
            for k, v in params.items()
        )
        st.markdown(
            f'<div class="nn-box" style="background:{C["op_bg"]};border-color:{C["op_border"]};">'
            f'<div class="nn-box-title" style="color:{C["op_border"]};">⚙️ Operation</div>'
            f'<table class="nn-compact-table">{op_lines}</table></div>',
            unsafe_allow_html=True,
        )
    with col_arr2:
        st.markdown('<div class="nn-flow-arrow">▶</div>', unsafe_allow_html=True)
    with col_out:
        st.markdown(
            f'<div class="nn-box" style="background:{C["output_bg"]};border-color:{C["output_border"]};">'
            f'<div class="nn-box-title" style="color:{C["output_border"]};">📤 Output Tensor</div>'
            f'<div class="nn-shape" style="color:{C["output_border"]};">{outp["shape"]}</div>'
            f'<table class="nn-compact-table">'
            + "".join(_dim_line(k, v) for k, v in outp["meaning"].items())
            + '</table></div>',
            unsafe_allow_html=True,
        )

    # ════════════════════════════════════════════
    # Tensor Transformation  (colored table)
    # ════════════════════════════════════════════
    st.markdown(
        f'<div class="nn-section-header" style="color:{C["transform_border"]};">'
        f'🔄 Tensor Transformation</div>',
        unsafe_allow_html=True,
    )
    trans_rows = "".join(
        f'<tr>'
        f'<td style="font-weight:500;opacity:0.7;">{dim}</td>'
        f'<td style="font-family:monospace;font-weight:600;color:{C["input_border"]};">{info["from"]}</td>'
        f'<td style="text-align:center;font-size:1.1rem;">{info.get("symbol", "→")}</td>'
        f'<td style="font-family:monospace;font-weight:600;color:{C["output_border"]};">{info["to"]}</td>'
        f'<td style="opacity:0.7;font-size:0.85rem;">{info.get("note", "")}</td>'
        f'</tr>'
        for dim, info in trans.items()
    )
    st.markdown(
        f'<div class="nn-box" style="background:{C["transform_bg"]};border-color:{C["transform_border"]};">'
        f'<table style="width:100%;border-collapse:collapse;font-size:0.9rem;">'
        f'<tr style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.5px;opacity:0.5;">'
        f'<td>Dimension</td><td>Input</td><td style="text-align:center;"></td><td>Output</td><td>Note</td></tr>'
        f'{trans_rows}</table></div>',
        unsafe_allow_html=True,
    )

    # ════════════════════════════════════════════
    # Columns: Math Reason | Learned Info | Purpose
    # ════════════════════════════════════════════
    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        st.markdown(
            f'<div class="nn-box" style="background:#f5f5f5;border-color:#757575;">'
            f'<div class="nn-box-title" style="color:#424242;">📐 Mathematical Reason</div>'
            f'<div style="font-size:0.85rem;line-height:1.5;">{math}</div></div>',
            unsafe_allow_html=True,
        )
    with mc2:
        st.markdown(
            f'<div class="nn-box" style="background:{C["output_bg"]};border-color:{C["output_border"]};">'
            f'<div class="nn-box-title" style="color:{C["output_border"]};">🧠 What Was Learned</div>'
            f'<div style="font-size:0.85rem;line-height:1.5;">{learned}</div></div>',
            unsafe_allow_html=True,
        )
    with mc3:
        st.markdown(
            f'<div class="nn-box" style="background:{C["op_bg"]};border-color:{C["op_border"]};">'
            f'<div class="nn-box-title" style="color:{C["op_border"]};">🎯 Why This Layer Exists</div>'
            f'<div style="font-size:0.85rem;line-height:1.5;">{purpose}</div></div>',
            unsafe_allow_html=True,
        )

    # ════════════════════════════════════════════
    # Key Takeaway
    # ════════════════════════════════════════════
    st.markdown(
        f'<div class="nn-key-takeaway" style="background:{C["input_bg"]};color:{C["input_border"]};border:1px solid {C["input_border"]}33;">'
        f'💡 <strong>Key Takeaway:</strong> {kt}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("</div>", unsafe_allow_html=True)


def _render_separator() -> None:
    st.markdown(
        '<div style="text-align:center;font-size:1.5rem;padding:0.15rem 0;opacity:0.4;">▼</div>',
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────
def render_nn_walkthrough() -> None:
    """Render the full neural network walkthrough panel.

    Call after a prediction to show detailed Feature Transformation Summaries
    for every block in the LipNet architecture.  All data is static —
    no model is queried, no inference is run.
    """
    _inject_css()

    with st.expander(
        "🧠 **Neural Network Walkthrough — Feature Transformation Summaries**",
        expanded=False,
    ):
        st.markdown(
            '<div style="font-size:0.9rem;opacity:0.7;margin-bottom:0.6rem;">'
            "Each block shows what happens to the data tensor as it flows through the LipNet architecture. "
            "Input ➔ Operation ➔ Output, with mathematical reasoning and learned insights."
            "</div>",
            unsafe_allow_html=True,
        )

        total = len(NN_STEPS)
        current = st.session_state.get("nn_step_progress", total)
        step_progress = st.slider(
            "🔍 Step through layers",
            min_value=1, max_value=total,
            value=min(max(current, 1), total),
            key="nn_walkthrough_slider",
            help="Drag to jump to any layer in the network.",
        )
        st.session_state["nn_step_progress"] = step_progress

        steps_to_show = NN_STEPS[:step_progress]
        c1, c2 = st.columns([6, 1])
        with c1:
            st.caption(f"Showing {len(steps_to_show)} of {total} layers ({step_progress}/{total})")
        with c2:
            if step_progress < total:
                if st.button("⏭ Next layer", use_container_width=True):
                    st.session_state["nn_step_progress"] = step_progress + 1
                    st.rerun()

        for i, step in enumerate(steps_to_show):
            _render_step(step, i)
            if i < len(steps_to_show) - 1:
                _render_separator()

        if step_progress >= total:
            st.success(
                "🎉 **Complete!** You have walked through all 15 stages of the LipNet pipeline: "
                "mouth-crop preprocessing → 3 Conv3D+Pool blocks → Flatten → "
                "2 Bidirectional LSTMs → Dense projection → CTC+Beam decoding → final prediction."
            )

        with st.expander("📊 Quick-reference summary table", expanded=False):
            rows = []
            for s in NN_STEPS:
                rows.append({
                    "#": s["step"],
                    "Layer": s["layer_name"],
                    "Input": s["input_tensor"]["shape"],
                    "Output": s["output_tensor"]["shape"],
                })
            st.dataframe(rows, use_container_width=True, hide_index=True)


def render_nn_legend() -> None:
    """Render a compact color legend."""
    st.markdown("#### 🎨 Legend")
    cols = st.columns(len(CATEGORY_COLORS))
    for (_, cc), col in zip(CATEGORY_COLORS.items(), cols):
        with col:
            st.markdown(
                f'<div style="text-align:center;">'
                f'<div style="display:inline-block;width:18px;height:18px;border-radius:4px;'
                f'background:{cc["bg"]};border:2px solid {cc["border"]};"></div>'
                f'<div style="font-size:0.65rem;margin-top:2px;">{cc["icon"]} {cc["label"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
