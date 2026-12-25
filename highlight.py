"""
Type what to look for and see it boxed in the live camera stream.

  python3 highlight.py                     lists the cameras
  python3 highlight.py --camera 2          then open http://localhost:8000
  python3 highlight.py --camera clip.mp4   plays a video file on a loop instead

Uses Grounding DINO: BERT reads the text, a vision transformer reads the image, and the two are
combined to find the boxes that match the words.
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Highlight</title>
<style>
  body { font: 16px system-ui, sans-serif; max-width: 960px; margin: 24px auto; padding: 0 16px;
         background: #15181c; color: #e8eaed }
  img { width: 100%; border-radius: 8px; background: #000; display: block }
  form { display: flex; gap: 8px; margin: 16px 0 8px }
  input[type=text] { flex: 1; min-width: 0; font: inherit; padding: 10px 12px; border-radius: 6px;
                     border: 1px solid #5f6670; background: #20242a; color: inherit }
  button { font: inherit; padding: 10px 18px; border: 0; border-radius: 6px; background: #7ee081; color: #10240f }
  label { display: flex; gap: 12px; align-items: center }
  input[type=range] { flex: 1 }
  #status { min-height: 1.5em; color: #b6bcc4 }
</style>
<img src="/stream" alt="Live camera stream">
<form id="form">
  <input type="text" id="text" aria-label="What to highlight" autofocus autocomplete="off"
         placeholder="What to highlight, e.g. scissors, tape">
  <button>Highlight</button>
</form>
<label>Minimum confidence <input type="range" id="threshold" min="0.15" max="0.9" step="0.05">
  <output id="value"></output></label>
<p id="status" role="status"></p>
<script>
  const $ = id => document.getElementById(id)
  const send = () => fetch('/settings', {method: 'POST',
    body: JSON.stringify({text: $('text').value, threshold: +$('threshold').value})})
  const show = () => $('value').textContent = Math.round($('threshold').value * 100) + '%'
  $('form').onsubmit = e => { e.preventDefault(); send() }
  $('threshold').oninput = () => { show(); send() }
  let loaded = false
  async function refresh() {
    try {
      const s = await (await fetch('/status')).json()
      if (!loaded) { $('text').value = s.text; $('threshold').value = s.threshold; show(); loaded = true }
      $('status').textContent = s.message
    } catch { $('status').textContent = 'Lost connection to highlight.py' }
    setTimeout(refresh, 500)
  }
  refresh()
</script></html>"""

COLORS = [(129, 224, 126), (80, 176, 255), (255, 170, 90), (200, 130, 255), (90, 230, 240)]  # BGR

class State:
    """Shared between the camera, detector and web threads."""
    changed = threading.Condition()  # notified on every new frame
    frame = None      # latest image (BGR), or None while the camera is unavailable
    frame_id = 0
    text = ""
    threshold = 0.35
    found = ("", [])  # the text that was searched for, and its [(label, score, box)]
    ms = 0

def cameras():
    # Index 0 is the device that gives images; the others carry metadata
    found = []
    for d in Path("/sys/class/video4linux").glob("video*"):
        if (d / "index").read_text().strip() == "0":
            found.append((int(d.name[5:]), (d / "name").read_text().strip()))
    return sorted(found)

def set_frame(frame):
    with State.changed:
        State.frame = frame
        State.frame_id += 1
        State.changed.notify_all()

def read_camera(source):
    is_file = not source.isdigit()
    while True:
        capture = cv2.VideoCapture(source if is_file else int(source))
        delay = 1 / (capture.get(cv2.CAP_PROP_FPS) or 30) if is_file else 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            set_frame(frame)
            time.sleep(delay)
        capture.release()
        if not is_file:  # unplugged or busy: keep trying
            set_frame(None)
            time.sleep(1)

def phrases(text):
    return [p.strip() for p in text.lower().replace(".", ",").split(",") if p.strip()]

def detect(model_name, size):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_name).to(device).eval()
    print(f"Ready on {device}")
    last = None
    while True:
        with State.changed:
            State.changed.wait_for(lambda: State.frame is not None and phrases(State.text)
                                   and (State.frame_id, State.text) != last)
            frame, text = State.frame, State.text
            last = (State.frame_id, text)
        start = time.time()
        inputs = processor(images=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), text=". ".join(phrases(text)) + ".",
                           size=dict(shortest_edge=size, longest_edge=size * 2),
                           return_tensors="pt").to(device)
        with torch.no_grad(), torch.autocast(device, torch.float16, enabled=device == "cuda"):
            outputs = model(**inputs)
        result = processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=0.15, text_threshold=0.25, target_sizes=[frame.shape[:2]])[0]
        State.found = (text, list(zip(result["text_labels"], result["scores"].tolist(),
                                      result["boxes"].int().tolist())))
        State.ms = (time.time() - start) * 1000

def matches():
    text, found = State.found
    return [m for m in found if m[1] >= State.threshold] if text == State.text else []

def draw(frame):
    frame = frame.copy()
    names = phrases(State.text)
    for label, score, (x1, y1, x2, y2) in matches():
        color = COLORS[names.index(label) % len(COLORS)] if label in names else COLORS[0]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        caption = f"{label} {score:.0%}"
        (w, h), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y = max(y1, h + 8)
        cv2.rectangle(frame, (x1, y - h - 8), (x1 + w + 6, y), color, -1)
        cv2.putText(frame, caption, (x1 + 3, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return frame

def message():
    if State.frame is None:
        return "Waiting for the camera"
    if not phrases(State.text):
        return "Type what to highlight, separated by commas"
    if State.found[0] != State.text:
        return "Searching"
    return f"{len(matches()) or 'No'} match{'' if len(matches()) == 1 else 'es'} | {State.ms:.0f} ms per search"

class Handler(BaseHTTPRequestHandler):
    def reply(self, body, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.reply(PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/status":
            status = dict(text=State.text, threshold=State.threshold, message=message())
            self.reply(json.dumps(status).encode(), "application/json")
        elif self.path == "/stream":
            self.stream()
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/settings":
            return self.send_error(404)
        try:
            settings = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text, threshold = str(settings["text"])[:200], float(settings["threshold"])
        except (KeyError, TypeError, ValueError):
            return self.send_error(400)
        with State.changed:
            State.text, State.threshold = text, threshold
            State.changed.notify_all()
        self.reply(b"{}", "application/json")

    def stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        sent = 0
        try:
            while True:
                with State.changed:
                    State.changed.wait_for(lambda: State.frame is not None and State.frame_id != sent)
                    frame, sent = State.frame, State.frame_id
                jpeg = cv2.imencode(".jpg", draw(frame))[1].tobytes()
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n"
                                 % (len(jpeg), jpeg))
        except (BrokenPipeError, ConnectionResetError):
            pass  # the page was closed

    def log_message(self, *args):
        pass

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Highlight what you type in a camera stream")
    parser.add_argument("--camera", help="camera number, or a video file")
    parser.add_argument("--host", default="127.0.0.1",
                        help="use 0.0.0.0 to open the page from another computer; anyone on the network can then watch")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--size", type=int, default=480, help="search resolution: lower is faster, higher finds smaller things")
    parser.add_argument("--model", default="IDEA-Research/grounding-dino-tiny")
    args = parser.parse_args()

    if args.camera is None:
        print("Choose a camera with --camera NUMBER:")
        for number, name in cameras():
            print(f"  {number}  {name}")
        raise SystemExit(1)
    if not args.camera.isdigit() and not Path(args.camera).is_file():
        raise SystemExit(f"No such video file: {args.camera}")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    threading.Thread(target=read_camera, args=(args.camera,), daemon=True).start()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Open http://localhost:{args.port}")
    try:
        detect(args.model, args.size)  # runs until Ctrl+C
    except KeyboardInterrupt:
        pass
