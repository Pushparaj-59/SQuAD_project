"""Run this one. Prepares the model the first time, then starts the app and opens the browser."""
import threading
import webbrowser

from setup_model import ensure_model

if __name__ == "__main__":
    ensure_model()
    from app import app

    threading.Timer(1.5, webbrowser.open, ["http://127.0.0.1:5000"]).start()
    print("Open http://127.0.0.1:5000   (press Ctrl+C here to stop)")
    app.run(host="127.0.0.1", port=5000, debug=False)
