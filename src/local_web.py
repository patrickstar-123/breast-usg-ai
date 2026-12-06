"""Ultra-fast stdlib local server for the Breast Ultrasound Screening web UI."""
import argparse
import base64
import glob
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
import os
import random
import threading
import urllib.error
import urllib.request
import webbrowser

from src.case_store import CaseStore

DEFAULT_API_URL = "https://breast-usg-api-qvlnar2aza-as.a.run.app"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_WEB_DIR = os.path.join(PROJECT_ROOT, "web")
DEFAULT_DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
DEFAULT_CASES_DIR = os.path.join(PROJECT_ROOT, "saved_cases")


def find_demo_images(dataset_dir=DEFAULT_DATASET_DIR):
    """Return sorted dataset image paths (excluding *_mask*.png)."""
    if not os.path.isdir(dataset_dir):
        return []
    return sorted(
        p
        for p in glob.glob(os.path.join(glob.escape(dataset_dir), "*", "*.png"))
        if "_mask" not in os.path.basename(p)
    )


def _read_combined_mask_b64(img_path):
    """Return base64 PNG for mask(s) associated with img_path, or None if normal/missing."""
    base_name = os.path.splitext(img_path)[0]
    mask_files = sorted(glob.glob(f"{glob.escape(base_name)}_mask*.png"))
    if not mask_files:
        return None
    if len(mask_files) == 1:
        with open(mask_files[0], "rb") as f:
            return base64.b64encode(f.read()).decode("ascii")

    try:
        import numpy as np
        from PIL import Image

        merged = None
        for mp in mask_files:
            with Image.open(mp) as pim:
                arr = np.asarray(pim.convert("L")) > 127
                merged = arr if merged is None else np.logical_or(merged, arr)
        buf = io.BytesIO()
        Image.fromarray(merged.astype(np.uint8) * 255, mode="L").save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        with open(mask_files[0], "rb") as f:
            return base64.b64encode(f.read()).decode("ascii")


def build_demo_sample_payload(dataset_dir=DEFAULT_DATASET_DIR, rng=None):
    """Pick a sample scan from dataset_dir and return JSON-serializable image + optional GT mask."""
    imgs = find_demo_images(dataset_dir)
    if not imgs:
        return None
    picker = rng.choice if rng is not None else random.choice
    img_path = picker(imgs)
    with open(img_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode("ascii")

    return {
        "filename": os.path.basename(img_path),
        "true_label": os.path.basename(os.path.dirname(img_path)),
        "image_png_b64": img_b64,
        "gt_mask_png_b64": _read_combined_mask_b64(img_path),
    }


def make_handler(
    web_dir=DEFAULT_WEB_DIR,
    dataset_dir=DEFAULT_DATASET_DIR,
    api_url=DEFAULT_API_URL,
    api_key=None,
    cases_dir=DEFAULT_CASES_DIR,
):
    """Create a ThreadingHTTPServer request handler bound to web_dir, api_url, and CaseStore."""
    web_root = os.path.abspath(web_dir)
    upstream = api_url.rstrip("/")
    store = CaseStore(cases_dir)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def _send_bytes(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status, payload):
            self._send_bytes(status, json.dumps(payload).encode("utf-8"), "application/json")

        def _read_json_body(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                raise ValueError("Request body is empty.")
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def _serve_file(self, rel_path):
            full_path = os.path.abspath(os.path.join(web_root, rel_path.lstrip("/")))
            if not full_path.startswith(web_root) or not os.path.isfile(full_path):
                self._send_json(404, {"detail": "Not found"})
                return
            mime, _ = mimetypes.guess_type(full_path)
            if full_path.endswith(".js"):
                mime = "application/javascript; charset=utf-8"
            elif full_path.endswith(".css"):
                mime = "text/css; charset=utf-8"
            elif full_path.endswith(".html"):
                mime = "text/html; charset=utf-8"
            with open(full_path, "rb") as f:
                self._send_bytes(200, f.read(), mime or "application/octet-stream")

        def _proxy(self, method, path):
            target = f"{upstream}{path}"
            headers = {}
            if api_key:
                headers["X-API-Key"] = api_key
            body = None
            if method == "POST":
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length > 0 else b""
                if self.headers.get("Content-Type"):
                    headers["Content-Type"] = self.headers["Content-Type"]

            req = urllib.request.Request(target, data=body, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    resp_body = resp.read()
                    ctype = resp.headers.get("Content-Type", "application/json")
                    self._send_bytes(resp.status, resp_body, ctype)
            except urllib.error.HTTPError as err:
                err_body = err.read()
                ctype = err.headers.get("Content-Type", "application/json") if err.headers else "application/json"
                self._send_bytes(err.code, err_body, ctype)
            except Exception as exc:
                self._send_json(502, {"detail": f"Upstream API unreachable: {exc}"})

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/" or path == "/index.html":
                self._serve_file("index.html")
            elif path.startswith("/assets/"):
                self._serve_file(path[len("/assets/") :])
            elif path == "/health":
                self._proxy("GET", "/health")
            elif path == "/demo-available":
                self._send_json(200, {"available": bool(find_demo_images(dataset_dir))})
            elif path == "/demo-sample":
                sample = build_demo_sample_payload(dataset_dir)
                if sample is None:
                    self._send_json(404, {"detail": "No local dataset scans found."})
                else:
                    self._send_json(200, sample)
            elif path == "/cases":
                self._send_json(200, store.list_cases())
            elif path.startswith("/cases/"):
                parts = [p for p in path[len("/cases/") :].split("/") if p]
                if len(parts) == 1:
                    case = store.get_case(parts[0])
                    if case is None:
                        self._send_json(404, {"detail": "Case not found."})
                    else:
                        self._send_json(200, case)
                elif len(parts) == 2:
                    raw = store.get_case_file(parts[0], parts[1])
                    if raw is None:
                        self._send_json(404, {"detail": "Case file not found."})
                    else:
                        self._send_bytes(200, raw, "image/png")
                else:
                    self._send_json(404, {"detail": "Not found"})
            else:
                self._send_json(404, {"detail": "Not found"})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path == "/predict":
                self._proxy("POST", "/predict")
            elif path == "/cases":
                try:
                    payload = self._read_json_body()
                    saved = store.save_case(
                        image_b64=payload.get("image_png_b64"),
                        result=payload.get("result") or {},
                        filename=payload.get("filename") or "scan.png",
                        source=payload.get("source") or "upload",
                        gt_mask_b64=payload.get("gt_mask_png_b64"),
                        gt_label=payload.get("gt_label"),
                    )
                    self._send_json(201, saved)
                except (ValueError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"detail": str(exc)})
            else:
                self._send_json(404, {"detail": "Not found"})

        def do_DELETE(self):
            path = self.path.split("?", 1)[0]
            if path.startswith("/cases/"):
                parts = [p for p in path[len("/cases/") :].split("/") if p]
                if len(parts) == 1 and store.delete_case(parts[0]):
                    self._send_json(200, {"deleted": True, "id": parts[0]})
                    return
                self._send_json(404, {"detail": "Case not found."})
                return
            self._send_json(404, {"detail": "Not found"})

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Serve the lightweight Breast USG web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--api-url", default=os.getenv("BUSI_API_URL") or DEFAULT_API_URL)
    parser.add_argument("--cases-dir", default=os.getenv("BUSI_CASES_DIR") or DEFAULT_CASES_DIR)
    parser.add_argument("--open", action="store_true", help="Open the browser after binding.")
    args = parser.parse_args()

    api_key = os.getenv("BUSI_API_KEY")
    handler = make_handler(
        web_dir=DEFAULT_WEB_DIR,
        dataset_dir=DEFAULT_DATASET_DIR,
        api_url=args.api_url,
        api_key=api_key,
        cases_dir=args.cases_dir,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://localhost:{args.port}"
    print(f"Breast Ultrasound Screening ready at {url} (API: {args.api_url})")
    if args.open:
        threading.Timer(0.15, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
