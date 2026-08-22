"""LipNet-AI Professional Training Pipeline.

A research-grade training framework for mouth-crop image classifiers
with tf.data pipelines, mixed-precision training, comprehensive metrics,
and automated reporting.

Modules
-------
config      : Training configuration and hyperparameters.
dataset     : Dataset scanning, reports, and tf.data pipelines.
preprocess  : Image loading, processing, and augmentation.
model_builder : Model construction with the preserved architecture.
trainer     : Training orchestrator with advanced features.
callbacks   : Custom callbacks (dashboard, schedulers, checkpointing).
metrics     : Evaluation metrics (confusion matrix, classification report).
visualization : Training graphs, feature maps, and Grad-CAM.
report      : HTML and PDF training report generation.
utils       : Common utilities (logging, timers, GPU monitoring).
"""

__version__ = "2.0.0"
__author__  = "LipNet-AI Research Team"
