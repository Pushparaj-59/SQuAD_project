# Ask your document

Paste or upload a document, ask a question in plain English, and see the answer highlighted in the text. If the answer is not there, the page says so.

The model is [`deepset/roberta-base-squad2`](https://huggingface.co/deepset/roberta-base-squad2) (CC BY 4.0): RoBERTa-base, fine-tuned by deepset on [SQuAD 2.0](https://huggingface.co/datasets/rajpurkar/squad_v2) (CC BY-SA 4.0). To train it further and use your own weights, run `notebooks/Train_and_export.ipynb` on a Colab GPU, then `python -m zipfile -e qa_export.zip model`.

**This is a student project and it makes mistakes.** The confidence is the model's own score, not a guarantee. Do not rely on it for legal, medical or financial decisions.

## Run it

Python 3.10 or newer is needed.

```bash
git clone <repository URL> qa-docs-app
cd qa-docs-app
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS or Linux
pip install -r requirements.txt
```

Then start it:

```bash
python start.py
```

The first run downloads the model (about 500 MB) and fills the `model` folder. The browser opens at http://127.0.0.1:5000.

## Test it

```bash
python run_checks.py      # parity, unseen inputs, invalid inputs, CPU time, screenshots
python make_report.py     # builds the Milestone 3 PDF from the results
```

## Files

| File | Purpose |
|---|---|
| `notebooks/Train_and_export.ipynb` | Trains the model on a Colab GPU and writes `qa_export.zip` |
| `notebooks/Export_local.ipynb` | Exports the published model on a CPU; run by `setup_model.py` |
| `start.py` | Prepares the model if needed, then starts the app |
| `app.py` | Flask routes |
| `documents.py` | Reads uploads and checks the input |
| `inference.py` | Loads the model and finds the answer |
| `run_checks.py` | Runs the tests and saves `evidence/results.json` |
| `samples/` | Test documents that are not from SQuAD |

## Limits

- English only, trained on Wikipedia text
- Text-based PDFs only; a scan has no text to read
- Up to 60,000 characters or 5 MB per document
- One continuous answer per question; it cannot combine facts from different places
