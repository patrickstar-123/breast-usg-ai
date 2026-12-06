"""Stdlib-only local persistence, sequential case IDs, and clinical triage sorting."""
import base64
from datetime import datetime, timezone
import json
import os
import re
import shutil
import threading
import time

CASE_ID_RE = re.compile(r"^USG-\d{4,}$")
ALLOWED_CASE_FILES = frozenset({"scan.png", "mask.png", "gradcam.png", "gt_mask.png"})
PRIORITIES = ("urgent", "review", "routine", "clear")


def compute_triage(label, note=None):
    """Assign triage priority rank from model label and safety review note."""
    norm_label = str(label or "").strip().lower()
    if norm_label == "malignant":
        return {"priority": "urgent", "label": "Urgent", "rank": 1}
    if note:
        return {"priority": "review", "label": "Review", "rank": 2}
    if norm_label == "benign":
        return {"priority": "routine", "label": "Routine", "rank": 3}
    return {"priority": "clear", "label": "Clear", "rank": 4}


def _decode_b64(b64_str):
    if not b64_str:
        return None
    if "," in b64_str and b64_str.startswith("data:"):
        b64_str = b64_str.split(",", 1)[1]
    return base64.b64decode(b64_str)


def _encode_b64(raw_bytes):
    return base64.b64encode(raw_bytes).decode("ascii") if raw_bytes is not None else None


class CaseStore:
    """Thread-safe local disk store for analysed ultrasound scans and triage records."""

    def __init__(self, root_dir="saved_cases"):
        self.root_dir = os.path.abspath(root_dir)
        self.index_path = os.path.join(self.root_dir, "index.json")
        self._lock = threading.Lock()
        os.makedirs(self.root_dir, exist_ok=True)

    @staticmethod
    def validate_case_id(case_id):
        if not isinstance(case_id, str) or not CASE_ID_RE.match(case_id):
            return False
        return True

    def _read_index(self):
        if not os.path.isfile(self.index_path):
            return {"next_seq": 1, "cases": []}
        try:
            with open(self.index_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return {"next_seq": 1, "cases": []}
            data.setdefault("next_seq", 1)
            data.setdefault("cases", [])
            return data
        except (OSError, json.JSONDecodeError):
            return {"next_seq": 1, "cases": []}

    def _write_json_atomic(self, path, data):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp_path = f"{path}.tmp.{threading.get_ident()}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        os.replace(tmp_path, path)

    def _write_bytes_atomic(self, path, raw_bytes):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp_path = f"{path}.tmp.{threading.get_ident()}"
        with open(tmp_path, "wb") as f:
            f.write(raw_bytes)
        os.replace(tmp_path, path)

    def save_case(
        self,
        *,
        image_b64,
        result,
        filename="scan.png",
        source="upload",
        gt_mask_b64=None,
        gt_label=None,
    ):
        """Save image, masks, and result metadata locally under a new sequential USG-XXXX ID."""
        scan_bytes = _decode_b64(image_b64)
        if not scan_bytes:
            raise ValueError("image_png_b64 is required.")

        mask_bytes = _decode_b64(result.get("mask_png_b64"))
        gradcam_bytes = _decode_b64(result.get("gradcam_png_b64"))
        gt_bytes = _decode_b64(gt_mask_b64)

        label = str(result.get("label", "normal")).strip().lower()
        note = result.get("note") or None
        triage = compute_triage(label, note)
        created_epoch = time.time()
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        with self._lock:
            index = self._read_index()
            seq = int(index.get("next_seq", 1))
            case_id = f"USG-{seq:04d}"
            while os.path.exists(os.path.join(self.root_dir, case_id)):
                seq += 1
                case_id = f"USG-{seq:04d}"

            case_dir = os.path.join(self.root_dir, case_id)
            os.makedirs(case_dir, exist_ok=True)
            self._write_bytes_atomic(os.path.join(case_dir, "scan.png"), scan_bytes)
            if mask_bytes is not None:
                self._write_bytes_atomic(os.path.join(case_dir, "mask.png"), mask_bytes)
            if gradcam_bytes is not None:
                self._write_bytes_atomic(os.path.join(case_dir, "gradcam.png"), gradcam_bytes)
            if gt_bytes is not None:
                self._write_bytes_atomic(os.path.join(case_dir, "gt_mask.png"), gt_bytes)

            summary = {
                "id": case_id,
                "created_at": created_at,
                "created_epoch": created_epoch,
                "filename": os.path.basename(filename or "scan.png"),
                "source": source or "upload",
                "label": label,
                "confidence": float(result.get("confidence", 0.0)),
                "probabilities": result.get("probabilities") or {},
                "lesion_area_pct": float(result.get("lesion_area_pct", 0.0)),
                "note": note,
                "calibrated": bool(result.get("calibrated", False)),
                "temperature": result.get("temperature"),
                "inference_ms": result.get("inference_ms"),
                "gt_label": gt_label,
                "has_gt_mask": gt_bytes is not None,
                "triage": triage,
                "thumbnail_url": f"/cases/{case_id}/scan.png",
            }
            self._write_json_atomic(os.path.join(case_dir, "result.json"), summary)

            index["next_seq"] = seq + 1
            cases = [c for c in index.get("cases", []) if c.get("id") != case_id]
            cases.append(summary)
            index["cases"] = cases
            self._write_json_atomic(self.index_path, index)

        return summary

    def list_cases(self):
        """Return triage-sorted cases (Urgent -> Review -> Routine -> Clear, newest first)."""
        with self._lock:
            index = self._read_index()
            raw_cases = list(index.get("cases", []))

        sorted_cases = sorted(
            raw_cases,
            key=lambda c: (
                int((c.get("triage") or {}).get("rank", 99)),
                -float(c.get("created_epoch", 0.0)),
            ),
        )
        counts = {"all": len(sorted_cases)}
        for p in PRIORITIES:
            counts[p] = sum(1 for c in sorted_cases if (c.get("triage") or {}).get("priority") == p)
        return {"cases": sorted_cases, "counts": counts}

    def get_case(self, case_id):
        """Return stored case record + base64 PNG layers, or None if invalid/missing."""
        if not self.validate_case_id(case_id):
            return None
        case_dir = os.path.join(self.root_dir, case_id)
        result_path = os.path.join(case_dir, "result.json")
        if not os.path.isfile(result_path):
            return None

        with open(result_path, "r", encoding="utf-8") as f:
            summary = json.load(f)

        def read_opt(fname):
            p = os.path.join(case_dir, fname)
            if not os.path.isfile(p):
                return None
            with open(p, "rb") as fp:
                return _encode_b64(fp.read())

        return {
            **summary,
            "image_png_b64": read_opt("scan.png"),
            "mask_png_b64": read_opt("mask.png"),
            "gradcam_png_b64": read_opt("gradcam.png"),
            "gt_mask_png_b64": read_opt("gt_mask.png"),
        }

    def get_case_file(self, case_id, filename):
        """Return raw PNG bytes for an allowed case file, or None if invalid/missing."""
        if not self.validate_case_id(case_id) or filename not in ALLOWED_CASE_FILES:
            return None
        path = os.path.join(self.root_dir, case_id, filename)
        if not os.path.isfile(path):
            return None
        with open(path, "rb") as f:
            return f.read()

    def delete_case(self, case_id):
        """Delete a case directory and remove it from index.json atomically."""
        if not self.validate_case_id(case_id):
            return False

        with self._lock:
            case_dir = os.path.join(self.root_dir, case_id)
            index = self._read_index()
            before = len(index.get("cases", []))
            remaining = [c for c in index.get("cases", []) if c.get("id") != case_id]
            existed = len(remaining) < before or os.path.exists(case_dir)
            if os.path.exists(case_dir):
                shutil.rmtree(case_dir, ignore_errors=True)
            if existed:
                index["cases"] = remaining
                self._write_json_atomic(self.index_path, index)
            return existed
