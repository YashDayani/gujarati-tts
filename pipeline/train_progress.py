"""Turns tiny-voca's JSON training log into one short line every 500 steps."""
import json
import sys

for line in sys.stdin:
    try:
        record = json.loads(line)
    except ValueError:
        continue
    step = record.get("step")
    if isinstance(step, int) and (step % 500 == 0 or "validation_predicted_mel" in record):
        parts = [f"step {step}", f"mel {record.get('mel', 0):.3f}", f"{record.get('steps_per_second', 0):.2f} steps/s"]
        if "validation_predicted_mel" in record:
            parts.append(f"validation mel {record['validation_predicted_mel']:.3f}")
        print(", ".join(parts), flush=True)
