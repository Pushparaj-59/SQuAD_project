"""Flask routes. Run with:  python app.py   then open http://127.0.0.1:5000"""
from flask import Flask, jsonify, render_template, request

from documents import InputError, check_inputs, read_upload
from inference import QAModel

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

qa = QAModel()  # loaded once at start-up, not once per request

# Strictness shown to the user -> minimum P(answer). "balanced" is tuned on validation data.
THRESHOLDS = {
    "relaxed": qa.config["threshold"] / 2,
    "balanced": qa.config["threshold"],
    "strict": (1 + qa.config["threshold"]) / 2,
}


def run_request():
    """Shared by the page and the JSON route, so both behave the same way."""
    upload = request.files.get("file")
    if upload and upload.filename:
        document = read_upload(upload.filename, upload.read())
    else:
        document = request.form.get("document", "").replace("\r\n", "\n")
    question, document = check_inputs(request.form.get("question", ""), document)
    strictness = request.form.get("strictness", "balanced")
    threshold = THRESHOLDS.get(strictness, THRESHOLDS["balanced"])
    return question, document, qa.predict(question, document, threshold)


@app.get("/")
def home():
    return render_template("index.html", form={})


@app.post("/")
def ask():
    try:
        question, document, result = run_request()
    except InputError as exc:
        return render_template("index.html", form=request.form, error=str(exc)), 400
    form = {"question": question, "document": document,
            "strictness": request.form.get("strictness", "balanced")}
    return render_template("index.html", form=form, document=document, result=result)


@app.post("/api/predict")
def api_predict():
    try:
        _, _, result = run_request()
    except InputError as exc:
        return jsonify(error=str(exc)), 400
    return jsonify(result)


@app.errorhandler(413)
def too_large(_):
    message = "The file is too large (limit 5 MB)."
    if request.path.startswith("/api/"):
        return jsonify(error=message), 413
    return render_template("index.html", form={}, error=message), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
