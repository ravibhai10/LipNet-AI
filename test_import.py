"""Quick test: verify mouth_detection imports work."""
import sys
sys.path.insert(0, "app")
from mouth_detection import _timer_detect, _timer_crop, _timer_annotate, _timer_tensorflow, _timer_preview, _timer_recv, _timer_frame_interval, _frame_counter
print("OK — all timer imports succeeded")
print(f"  _timer_detect: {_timer_detect}")
print(f"  _frame_counter: {_frame_counter}")
