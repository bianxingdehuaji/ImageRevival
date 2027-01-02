"""Run the tail of the optics queue on a separate temporary database."""
import json
import time
import traceback

import finish_c46_queue as queue


def record(stage, **kw):
    queue.save("tail_status", dict(stage=stage, updated=time.strftime("%Y-%m-%d %H:%M:%S"), **kw))


if __name__ == "__main__":
    queue.state = record
    queue.PY.insert(1, "-u")
    try:
        for rid in [155, 154, 153, 152]:
            main = json.loads((queue.D / "status.json").read_text())
            if main.get("run", 0) >= 146 or main["stage"] == "complete":
                record("yielded_to_main")
                break
            queue.IDS = [rid]
            queue.optics()
        else:
            record("tail_complete", runs=[155, 154, 153, 152])
    except Exception:
        record("failed", detail=traceback.format_exc())
        raise
