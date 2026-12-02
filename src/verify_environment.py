
import importlib
import sys
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

packages = {
    "PyMuPDF": "pymupdf",
    "NumPy": "numpy",
    "Pandas": "pandas",
    "PyTorch": "torch",
    "Sentence Transformers": "sentence_transformers",
    "Transformers": "transformers",
    "Hugging Face Hub": "huggingface_hub",
    "Accelerate": "accelerate",
    "Safetensors": "safetensors",
    "FAISS": "faiss",
    "BM25": "rank_bm25",
    "Scikit-learn": "sklearn",
    "SymPy": "sympy",
    "Pint": "pint",
    "SciPy": "scipy",
    "Streamlit": "streamlit",
    "Plotly": "plotly",
    "Matplotlib": "matplotlib",
    "Schemdraw": "schemdraw",
    "Pillow": "PIL",
    "Google GenAI": "google.genai",
    "OpenAI": "openai",
    "Anthropic": "anthropic",
    "Python Dotenv": "dotenv",
    "Pytest": "pytest",
    "Requests": "requests",
    "Pydantic": "pydantic",
    "Rich": "rich"
}

passed = 0
failed = []

print("=" * 65)
print("ELECTROGUIDE AI - ENVIRONMENT VERIFICATION")
print("=" * 65)

print(f"\nPython: {sys.version.split()[0]}")
print(f"Interpreter: {sys.executable}")

print("\nDEPENDENCY CHECK")
print("-" * 65)

for name, module in packages.items():
    try:
        imported = importlib.import_module(module)
        version = getattr(imported, "__version__", "")
        print(f"[PASS] {name}: {version}")
        passed += 1

    except Exception as error:
        print(f"[FAIL] {name}: {error}")
        failed.append(name)

print("\nHARDWARE CHECK")
print("-" * 65)

import torch

cuda = torch.cuda.is_available()

print(f"CUDA available: {cuda}")
print(f"PyTorch CUDA version: {torch.version.cuda}")

if cuda:
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    memory = torch.cuda.get_device_properties(0).total_memory
    print(f"GPU memory: {memory / 1024**3:.2f} GB")

    x = torch.tensor([2.0, 3.0], device="cuda")
    assert x.sum().item() == 5.0
    print("[PASS] GPU computation")
else:
    print("[INFO] Running in CPU mode")

disk = shutil.disk_usage(ROOT)
print(f"Free disk space: {disk.free / 1024**3:.2f} GB")

print("\nTEXTBOOK CHECK")
print("-" * 65)

books = [
    "Fiore_DC_Electrical_Circuit_Analysis.pdf",
    "Fiore_Semiconductor_Devices.pdf"
]

for book in books:
    path = ROOT / "data" / "textbooks" / book

    if path.exists():
        print(f"[PASS] {book}")
    else:
        print(f"[FAIL] {book}")
        failed.append(book)

print("\nMATHEMATICAL ENGINE CHECK")
print("-" * 65)

import sympy as sp
import pint

ureg = pint.UnitRegistry()

resistance = (4 * ureg.kiloohm).to("ohm")
assert resistance.magnitude == 4000

current = sp.Rational(12, 4)
assert current == 3

print("[PASS] Unit conversion")
print("[PASS] Ohm's Law: 12 V / 4 ohm = 3 A")

print("\nFAISS CHECK")
print("-" * 65)

import faiss
import numpy as np

vectors = np.array(
    [[1, 0], [0, 1], [0.5, 0.5]],
    dtype=np.float32
)

index = faiss.IndexFlatL2(2)
index.add(vectors)

distances, ids = index.search(
    np.array([[1, 0]], dtype=np.float32),
    1
)

assert ids[0][0] == 0

print("[PASS] FAISS indexing and search")

print("\nBM25 CHECK")
print("-" * 65)

from rank_bm25 import BM25Okapi

corpus = [
    ["ohm", "law", "voltage", "resistance"],
    ["diode", "forward", "bias"],
    ["capacitor", "charge", "timing"]
]

bm25 = BM25Okapi(corpus)
scores = bm25.get_scores(["ohm", "law"])

assert int(np.argmax(scores)) == 0

print("[PASS] BM25 keyword retrieval")

print("\nLOCAL MODEL CHECK")
print("-" * 65)

for model in [
    "bge-small-en-v1.5",
    "bge-reranker-base"
]:
    path = ROOT / "models" / model

    if (path / "config.json").exists():
        print(f"[PASS] {model} configuration found")
    else:
        print(f"[FAIL] {model}")
        failed.append(model)

print("\n" + "=" * 65)
print(f"Dependencies passed: {passed}/{len(packages)}")
print(f"Failures: {len(failed)}")

if failed:
    print("Failed components:", ", ".join(failed))
    print("STATUS: FIX REQUIRED")
else:
    print("STATUS: ENVIRONMENT READY")

print("=" * 65)

sys.exit(1 if failed else 0)
