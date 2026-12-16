"""Builds Milestone3_Report.pdf from evidence/results.json, the screenshots and report_details.json.
Anything that has not been measured yet is printed in red as TO DO, never guessed."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Image, KeepTogether, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).parent
EV = ROOT / "evidence"
details = json.loads((ROOT / "report_details.json").read_text(encoding="utf-8"))
R = json.loads((EV / "results.json").read_text(encoding="utf-8")) if (EV / "results.json").exists() else None
WIDTH = A4[0] - 40 * mm - 12
GREEN, GREY, RED = colors.HexColor("#14573f"), colors.HexColor("#c9d1cd"), "#b3261e"
missing = []
TUNED = R is None or R["model"].get("fine_tuned_in_project", True)  # False when the published checkpoint is used as it is


def todo(what):
    missing.append(what)
    return f'<font color="{RED}"><b>TO DO:</b> {escape(what)}</font>'


body = ParagraphStyle("body", fontName="Helvetica", fontSize=10.5, leading=14.2, spaceAfter=6)
cell = ParagraphStyle("cell", parent=body, fontSize=9.2, leading=11.6, spaceAfter=0)
head = ParagraphStyle("head", parent=cell, fontName="Helvetica-Bold")
h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=14, leading=18, spaceBefore=9, spaceAfter=5, textColor=GREEN, keepWithNext=1)
h2 = ParagraphStyle("h2", parent=h1, fontSize=11.2, leading=14, spaceBefore=6, spaceAfter=3, textColor=colors.black)
title = ParagraphStyle("title", parent=h1, fontSize=19, leading=24, spaceBefore=0)
caption = ParagraphStyle("caption", parent=body, fontSize=9, leading=11.5, textColor=colors.HexColor("#4c5853"))
codestyle = ParagraphStyle("code", fontName="Courier", fontSize=8.6, leading=11, backColor=colors.HexColor("#f1f4f2"), borderPadding=6, spaceBefore=6, spaceAfter=11, leftIndent=6, rightIndent=6)

P = lambda t, s=body: Paragraph(t, s)
E = lambda t: escape(str(t))


def table(rows, widths):
    data = [[P(c, head) for c in rows[0]]] + [[P(c, cell) for c in r] for r in rows[1:]]
    t = Table(data, colWidths=[w * WIDTH for w in widths], repeatRows=1, spaceAfter=8)
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 1, GREEN), ("LINEBELOW", (0, 1), (-1, -1), 0.4, GREY),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 3),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 5), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return t


def picture(name, note, width, height):
    path = EV / name
    if path.exists():
        w, h = PILImage.open(path).size
        scale = min(width / w, height / h)
        item = Table([[Image(str(path), w * scale, h * scale)]], colWidths=[w * scale])
        item.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, GREY), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    else:
        item = Table([[P(todo(f"screenshot, evidence/{name}"), cell)]], colWidths=[width], rowHeights=[min(height, 42 * mm)])
        item.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, GREY), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    return [item, Spacer(1, 3), P(note, caption)]


def diagram():
    d = Drawing(WIDTH, 112)
    labels = [("Browser", ["index.html form", "style.css"]), ("Flask route", ["app.py", "documents.py"]),
              ("Inference module", ["inference.py", "windows, best span"]), ("Model", ["model/ folder", "RoBERTa weights"])]
    n, gap = 4, 34
    w = (WIDTH - gap * (n - 1)) / n
    for k, (name, lines) in enumerate(labels):
        x = k * (w + gap)
        d.add(Rect(x, 34, w, 62, rx=4, ry=4, fillColor=colors.HexColor("#eef4f1"), strokeColor=GREEN, strokeWidth=1))
        d.add(String(x + w / 2, 78, name, fontName="Helvetica-Bold", fontSize=10, textAnchor="middle"))
        for m, line in enumerate(lines):
            d.add(String(x + w / 2, 62 - 13 * m, line, fontName="Helvetica", fontSize=8.8, textAnchor="middle"))
        if k < n - 1:
            for y, a, b in ((74, x + w + 3, x + w + gap - 3), (52, x + w + gap - 3, x + w + 3)):
                s = 5 if b > a else -5
                d.add(Line(a, y, b - s, y, strokeWidth=1.1))
                d.add(Polygon([b, y, b - s, y + 3, b - s, y - 3], fillColor=colors.black, strokeWidth=0))
    d.add(String(0, 14, "Top arrows: question and document going in.  Bottom arrows: scores, then a dictionary, then HTML coming back.", fontName="Helvetica", fontSize=8.8))
    return d


s = [P("Milestone 3: the application and its testing", title)]
sid = E(details["student_id"]) or todo("student ID")
git = E(details["github_url"]) or todo("GitHub link")
s += [P(f"<b>{E(details['name'])}</b> &nbsp; Student ID: {sid}<br/>CMP020L016 Deep Learning Applications, 2026/27<br/>Repository: {git}"),
      P("The application answers a question about a document the user supplies. It highlights the answer in the text, or says that the document does not contain one. " + ("The model is RoBERTa-base, fine-tuned on SQuAD 2.0" if TUNED else "The model is the published checkpoint deepset/roberta-base-squad2 (RoBERTa-base, fine-tuned on SQuAD 2.0 by deepset)") + ". A small Flask app serves it on the user's own computer.")]

# 1
s += [P("1. The export", h1), P("The last section of the Colab notebook writes one folder, <font face='Courier'>qa_export</font>, and zips it. The app needs every file in it:" if TUNED else "The notebook <font face='Courier'>Export_local.ipynb</font> writes the files below into the app's <font face='Courier'>model</font> folder. It runs on a laptop CPU. The Colab notebook writes the same files, so weights trained there can replace these without changing the app."),
      table([["Artefact", "What it holds", "Why the app needs it"],
             ["model.safetensors, config.json", "Trained weights and layer sizes", "To rebuild the same network"],
             ["tokenizer files", "RoBERTa vocabulary and merge rules", "Text must be split exactly as it was in training"],
             ["app_config.json", "Window length 384, overlap 128, longest answer 30 tokens, no-answer threshold, versions", "The tuned settings are read from here, not retyped"],
             ["parity_reference.json", "Three inputs with the notebook's probabilities", "Used by the parity check in section 4"]], [.27, .38, .35]),
      P("This task has no class labels. The model outputs a start and an end position, and token 0 means \"no answer\". That rule is the equivalent of a label file. The code that writes the files, shortened:"),
      Preformatted(("""model.save_pretrained("qa_export")
tokenizer.save_pretrained("qa_export")
(EXPORT / "app_config.json").write_text(json.dumps({
    "max_length": 384, "stride": 128, "max_answer_tokens": 30,
    "threshold": threshold, "no_answer_token_index": 0, ...}))
(EXPORT / "parity_reference.json").write_text(json.dumps(parity))
shutil.make_archive("qa_export", "zip", "qa_export")""" if TUNED else """EXPORT = Path("../model")
model.save_pretrained(EXPORT)
tokenizer.save_pretrained(EXPORT)
(EXPORT / "parity_reference.json").write_text(json.dumps(parity))
(EXPORT / "app_config.json").write_text(json.dumps({
    "max_length": 384, "stride": 128, "max_answer_tokens": 30,
    "threshold": threshold, "no_answer_token_index": 0, ...}))"""), codestyle)]
if R:
    v = R["model"]["validation"]
    line = lambda n, r: [n, f"{r['exact_match']:.1f}", f"{r['f1']:.1f}", f"{r['answerability']:.1f}"]
    s += [P(f"The exported threshold is {R['model']['threshold']:.2f}. Validation results on {v['questions']:,} questions from the official validation file (the test articles are still untouched):"),
          table([["Model", "Exact match", "F1", "Answerability accuracy"]] + (
                [line("Starting checkpoint (deepset/roberta-base-squad2), threshold 0.50", v["starting_checkpoint"]),
                 line("After fine-tuning, threshold 0.50", v["fine_tuned"]),
                 line("After fine-tuning, tuned threshold (exported)", v["fine_tuned_tuned_threshold"])] if TUNED else
                [line("Published checkpoint, threshold 0.50", v["starting_checkpoint"]),
                 line("Published checkpoint, tuned threshold (exported)", v["starting_checkpoint_tuned_threshold"])]), [.49, .15, .12, .24])]
else:
    s += [P(todo("validation table and threshold, filled in from app_config.json"))]
if TUNED:
    s += [P("The starting checkpoint had already been trained on SQuAD 2.0 by its authors, so the first row is the fair comparison for this project's own training. The first version of the notebook also took its validation rows from inside the training rows. That leak is fixed: validation and test now come from the official validation file and are divided by article.")]
else:
    s += [P("<b>What was and was not trained here.</b> These weights were trained by deepset, not in this project. The project's own fine-tuning run was started on a CPU and stopped at step 134 of 2,500, so it produced no usable weights. What this project tuned is the no-answer threshold. The threshold was chosen on the same questions as the scores above, so the second row is slightly optimistic.")]

# 2
s += [P("2. The design", h1), diagram(),
      table([["Part", "What lives there"],
             ["Browser", "A form for the document, the question and the strictness setting. It holds no model code."],
             ["app.py (Flask)", "Two routes: <font face='Courier'>/</font> returns the page, <font face='Courier'>/api/predict</font> returns JSON for the tests. Both call the same function. The model loads once, when the server starts."],
             ["documents.py", "Reads .txt, .pdf and .docx files and checks the input. Bad input becomes a message before it reaches the model."],
             ["inference.py", "Splits the text into overlapping windows, runs the model, scores every possible span and returns the best one with its confidence."],
             ["model/", "The exported files. The weights are too big for a normal GitHub commit (100 MB file limit), " + ("so they are attached to a GitHub Release." if TUNED else "so each user creates them with setup_model.py.") + ""]], [.2, .8]),
      P("<b>Confidence.</b> The app compares the score of the best answer span with the score for \"no answer\" and turns the difference into a probability with the sigmoid function. If that probability is below the threshold, the page says \"Not found in this document\" and shows the confidence in that decision instead.")]

# 3
s += [P("3. The interface", h1)]
a = picture("screenshot_input.png", "Input: a pasted document, the question and the strictness setting.", WIDTH * .46, 98 * mm)
b = picture("screenshot_result.png", "Result: the answer, its confidence, the passage it came from, and the statement of what the system is for.", WIDTH * .5, 98 * mm)
two = Table([[a, b]], colWidths=[WIDTH * .48, WIDTH * .52]); two.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
s += [two, P("The answer is shown inside the original text so the user can check it. The page says that this is a student project that makes mistakes, that the confidence is the model's own score and not a guarantee, and that it should not be relied on for legal, medical or financial decisions.")]

# 4
s += [P("4. The testing evidence", h1)]
if R:
    m = R["machine"]
    s += [P(f"All tests were run by <font face='Courier'>run_checks.py</font>, which sends requests through the Flask routes. Run on {E(R['run_at'])}: {E(m['cpu'])}, {E(m['system'])}, Python {E(m['python'])}, PyTorch {E(m['torch'])}, transformers {E(m['transformers'])}.")]
else:
    s += [P(todo("run python run_checks.py on your laptop; it fills in this whole section"))]
s += [P("Parity: notebook against application", h2)]
if R:
    rows = [["Input", "Probability", "Notebook", "App", "Largest difference"]]
    for r in R["parity"]:
        keys = [("p_answer", "answer exists"), ("p_start", "start token"), ("p_end", "end token")]
        rows.append([E(r["name"]), "<br/>".join(n for _, n in keys), "<br/>".join(f"{r['notebook'][k]:.4f}" for k, _ in keys),
                     "<br/>".join(f"{r['app'][k]:.4f}" for k, _ in keys), f"{r['max_difference']:.6f}<br/>{'Pass' if r['pass'] else '<b>FAIL</b>'}"])
    good = sum(r["pass"] for r in R["parity"])
    s += [table(rows, [.31, .2, .15, .15, .19]), P(f"{good} of {len(R['parity'])} inputs pass. A pass means that all three probabilities agree within 0.005 and both sides choose the same span. The notebook and the app use separate prediction code, so this checks the preprocessing as well as the weights.")]
else:
    s += [table([["Input", "Notebook", "App"]] + [[n, todo("value"), todo("value")] for n in ("Short text", "Long text, several windows", "Question with no answer")], [.4, .3, .3])]
s += [P("Inputs that are not from the dataset", h2)]
cases = R["unseen"] if R else json.loads((ROOT / "samples" / "unseen_cases.json").read_text(encoding="utf-8"))
rows = [["Document and question", "Expected", "App's answer", "Confidence", "Result"]]
for r in cases:
    q = f"<b>{E(r['file'])}</b><br/>{E(r['question'])}"
    exp = E(r["expected"] or "Not found")
    rows.append([q, exp, E(r["answer"] or "Not found"), f"{100 * r['confidence']:.1f}%", "Correct" if r["correct"] else "<b>Wrong</b>"] if R else [q, exp, todo("run"), todo("run"), todo("run")])
s += [table(rows, [.33, .2, .22, .13, .12])]
if R:
    good = sum(r["correct"] for r in cases)
    s += [P(f"{good} of {len(cases)} answers are correct. The documents are a tenancy summary, a product manual and a volunteer handbook, written for this test. The handbook needs {max(r['windows'] for r in cases)} windows, and the last question has no answer in the text. An answer counts as correct when it contains the expected words or is contained in them.")]
s += [P("Invalid inputs", h2)]
if R:
    s += [table([["Input", "Status", "Message shown to the user"]] + [[E(r["input"]), str(r["status"]) + ("" if r["pass"] else " <b>FAIL</b>"), E(r["message"])] for r in R["invalid"]], [.3, .12, .58])]
else:
    s += [P("Wrong file type, empty document, empty question and a damaged PDF. " + todo("status and message for each"))]
if (EV / "screenshot_error.png").exists():
    s += [KeepTogether(picture("screenshot_error.png", "The page after uploading a .png file.", WIDTH * .62, 45 * mm))]
s += [P("Time for one prediction on a laptop CPU", h2)]
if R:
    s += [table([["Input", "Words", "Windows", "Median of 10 runs", "Slowest"]] + [[r["name"], str(r["words"]), str(r["windows"]), f"{r['median_s']:.2f} s", f"{r['slowest_s']:.2f} s"] for r in R["timing"]], [.3, .15, .15, .22, .18]),
          P("One warm-up run is not counted. Loading the model at start-up is not included. Time grows with the number of windows.")]
else:
    s += [P(todo("median time for a short and a long document"))]
s += [P("What the tests showed", h2), P(E(details["my_observations"]) or todo("two or three sentences of your own in report_details.json (my_observations): what went wrong, what surprised you, what you would change"))]

# 5
RUN = """# Download qa_export.zip from the repository's Releases page, then:
python -m zipfile -e qa_export.zip model

python app.py                     # open http://127.0.0.1:5000""" if TUNED else """
python start.py                   # first run prepares the model, then opens
                                  # http://127.0.0.1:5000"""
s += [P("5. How to run it", h1), P("These are the commands in the README. Python 3.10 or newer is needed."),
      Preformatted(f"""git clone {details['github_url'] or '<repository URL>'} qa-docs-app
cd qa-docs-app
python -m venv .venv
.venv\\Scripts\\activate            # Windows
source .venv/bin/activate         # macOS or Linux
pip install -r requirements.txt

{RUN}
python run_checks.py              # repeats the tests in section 4""", codestyle)]


def footer(c, d):
    c.setFont("Helvetica", 8.5); c.setFillColor(colors.HexColor("#4c5853"))
    c.drawString(20 * mm, 11 * mm, f"{details['name']}, Milestone 3"); c.drawRightString(A4[0] - 20 * mm, 11 * mm, str(d.page))


out = ROOT / ("Milestone3_Report_DRAFT.pdf" if missing else "Milestone3_Report.pdf")
doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=17 * mm, bottomMargin=19 * mm,
                        title="Milestone 3: the application and its testing", author=details["name"])
doc.build(s, onFirstPage=footer, onLaterPages=footer)
print(f"{out.name}: {doc.page} pages" + ("  (over the 5-page limit: shorten my_observations)" if doc.page > 5 else ""))
if missing:
    print("Still to do:", *sorted(set(missing)), sep="\n  - ")
