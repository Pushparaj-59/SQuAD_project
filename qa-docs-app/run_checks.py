"""Runs the Milestone 3 tests against the real app and saves evidence/results.json.

    python run_checks.py                 all tests and screenshots
    python run_checks.py --no-screenshots
"""
import io
import json
import platform
import re
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import torch
import transformers

from setup_model import ensure_model

ensure_model()
from app import app, qa  # noqa: E402  (needs the model folder to be filled)

ROOT = Path(__file__).parent
EVIDENCE = ROOT / "evidence"
EVIDENCE.mkdir(exist_ok=True)
client = app.test_client()  # sends requests through the Flask routes


def ask(document, question):
    return client.post("/api/predict", data={"document": document, "question": question})


def sample(name):
    return (ROOT / "samples" / name).read_text(encoding="utf-8").strip()


def cpu_name():
    try:
        if platform.system() == "Windows":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if platform.system() == "Darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        return re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())[1]
    except Exception:
        return platform.processor() or "unknown CPU"


def parity():
    rows = []
    for case in json.loads((ROOT / "model" / "parity_reference.json").read_text(encoding="utf-8")):
        got, ref = ask(case["document"], case["question"]).get_json(), case["notebook"]
        diff = max(abs(got[k] - ref[k]) for k in ("p_answer", "p_start", "p_end"))
        rows.append({"name": case["name"], "question": case["question"], "notebook": ref,
                     "app": {k: got[k] for k in ("p_answer", "p_start", "p_end", "best_span", "windows")},
                     "max_difference": diff,
                     "pass": diff < 0.005 and got["best_span"] == ref["best_span"]})
    return rows


def simplify(text):
    return " ".join(w for w in re.findall(r"\w+", text.lower()) if w not in {"a", "an", "the"})


def unseen():
    rows = []
    for case in json.loads((ROOT / "samples" / "unseen_cases.json").read_text(encoding="utf-8")):
        got = ask(sample(case["file"]), case["question"]).get_json()
        if case["expected"] is None:
            correct = not got["found"]
        else:
            a, b = simplify(got["answer"] or ""), simplify(case["expected"])
            correct = bool(a) and (a in b or b in a)
        rows.append({**case, "answer": got["answer"], "confidence": got["confidence"],
                     "windows": got["windows"], "correct": correct})
    return rows


def invalid():
    text = sample("tenancy.txt")
    tries = [
        ("Wrong file type (photo.png)", {"file": (io.BytesIO(b"\x89PNG\r\n"), "photo.png"), "question": "What is this?"}),
        ("Empty document", {"document": "   ", "question": "What is the rent?"}),
        ("Empty question", {"document": text, "question": ""}),
        ("Damaged PDF", {"file": (io.BytesIO(b"this is not a pdf"), "broken.pdf"), "question": "What is this?"}),
    ]
    rows = []
    for name, data in tries:
        r = client.post("/api/predict", data=data, content_type="multipart/form-data")
        body = r.get_json(silent=True) or {}
        rows.append({"input": name, "status": r.status_code, "message": body.get("error", ""),
                     "pass": r.status_code == 400 and bool(body.get("error"))})
    return rows


def timing():
    rows = []
    for name, file, question in [("Short document", "tenancy.txt", "How much is the deposit?"),
                                 ("Long document", "handbook_long.txt", "How long are books lent for?")]:
        doc = sample(file)
        qa.predict(question, doc)  # warm-up, not counted
        times = []
        for _ in range(10):
            t = time.perf_counter()
            result = qa.predict(question, doc)
            times.append(time.perf_counter() - t)
        rows.append({"name": name, "words": len(doc.split()), "windows": result["windows"],
                     "median_s": statistics.median(times), "slowest_s": max(times)})
    return rows


def screenshots():
    from playwright.sync_api import sync_playwright
    from werkzeug.serving import make_server

    server = make_server("127.0.0.1", 5055, app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as p:
            browser = None
            for channel in ("chrome", "msedge", None):  # use an installed browser if there is one
                try:
                    browser = p.chromium.launch(channel=channel)
                    break
                except Exception:
                    continue
            if browser is None:
                raise RuntimeError("no browser found")
            page = browser.new_page(viewport={"width": 840, "height": 700}, device_scale_factor=2)
            page.goto("http://127.0.0.1:5055/")
            page.fill("#doc", sample("tenancy.txt"))
            page.fill("#q", "How quickly does the tenant have to report a leak?")
            page.screenshot(path=EVIDENCE / "screenshot_input.png", full_page=True)
            page.click("button")
            page.wait_for_selector("#result")
            page.screenshot(path=EVIDENCE / "screenshot_result.png")
            page.goto("http://127.0.0.1:5055/")
            page.set_input_files("#file", {"name": "photo.png", "mimeType": "image/png", "buffer": b"\x89PNG"})
            page.fill("#q", "What is this?")
            page.click("button")
            page.wait_for_selector(".error")
            page.screenshot(path=EVIDENCE / "screenshot_error.png", clip={"x": 0, "y": 0, "width": 840, "height": 330})
            browser.close()
    finally:
        server.shutdown()


if __name__ == "__main__":
    results = {
        "run_at": datetime.now().strftime("%d %B %Y, %H:%M"),
        "machine": {"cpu": cpu_name(), "system": f"{platform.system()} {platform.release()}",
                    "python": platform.python_version(), "torch": torch.__version__,
                    "transformers": transformers.__version__},
        "model": qa.config, "parity": parity(), "unseen": unseen(), "invalid": invalid(), "timing": timing(),
    }
    (EVIDENCE / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\nPARITY (notebook / app)")
    for r in results["parity"]:
        print(f"  {'PASS' if r['pass'] else 'FAIL'}  {r['name']}: {r['notebook']['p_answer']:.4f} / {r['app']['p_answer']:.4f}")
    print("UNSEEN INPUTS")
    for r in results["unseen"]:
        print(f"  {'RIGHT' if r['correct'] else 'WRONG'}  {r['question']} -> {r['answer'] or 'Not found'} ({r['confidence']:.1%})")
    print("INVALID INPUTS")
    for r in results["invalid"]:
        print(f"  {'PASS' if r['pass'] else 'FAIL'}  {r['input']}: {r['status']} {r['message']}")
    print("TIME FOR ONE PREDICTION")
    for r in results["timing"]:
        print(f"  {r['name']}: {r['median_s']:.2f} s")

    if "--no-screenshots" not in sys.argv:
        try:
            screenshots()
            print("\nScreenshots saved in evidence/")
        except Exception as exc:
            print(f"\nScreenshots not taken ({exc}).\nRun 'python app.py' and save your own as evidence/screenshot_input.png,"
                  "\nscreenshot_result.png and screenshot_error.png.")
    print("Next: fill in report_details.json, then run  python make_report.py")
