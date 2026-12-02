
from pathlib import Path
import gc
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 65)
print("ElectroGuide AI - Model Setup")
print("=" * 65)

print(f"PyTorch: {torch.__version__}")
print(f"Device: {device}")

if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

embedding_path = MODEL_DIR / "bge-small-en-v1.5"
reranker_path = MODEL_DIR / "bge-reranker-base"

# Model 1: Embeddings
print("\n[1/2] Loading embedding model...")

embedding_model = SentenceTransformer(
    str(embedding_path) if embedding_path.exists()
    else "BAAI/bge-small-en-v1.5",
    device=device
)

embedding_model.save(str(embedding_path))

embeddings = embedding_model.encode(
    [
        "What is Ohm's Law?",
        "Explain the working of a diode."
    ],
    normalize_embeddings=True
)

assert embeddings.shape == (2, 384)

print(f"Embedding shape: {embeddings.shape}")
print("Embedding model test: PASSED")

del embedding_model
gc.collect()

if device == "cuda":
    torch.cuda.empty_cache()

# Model 2: Reranker
print("\n[2/2] Loading reranker model...")

reranker = CrossEncoder(
    str(reranker_path) if reranker_path.exists()
    else "BAAI/bge-reranker-base",
    device=device,
    max_length=512
)

reranker.save(str(reranker_path))

pairs = [
    [
        "What is Ohm's Law?",
        "Voltage equals current multiplied by resistance."
    ],
    [
        "What is Ohm's Law?",
        "A transistor can be used as an amplifier."
    ]
]

scores = reranker.predict(pairs)

print(f"Relevant passage score: {scores[0]}")
print(f"Unrelated passage score: {scores[1]}")

# Verify the saved reranker using explicit query-passage pairs
verification_model = CrossEncoder(
    "models/bge-reranker-base",
    device="cpu"
)

query = "What is Ohm law?"

pairs = [
    (
        query,
        "Ohm law states that voltage equals current "
        "multiplied by resistance."
    ),
    (
        query,
        "A capacitor stores electrical energy in an electric field."
    ),
    (
        query,
        "A transistor is used for amplification and switching."
    )
]

scores = verification_model.predict(pairs)

print("Relevant passage score:", float(scores[0]))
print("Unrelated passage scores:", scores[1:])

assert scores[0] > max(scores[1:]), (
    "Reranker verification failed"
)

print("Reranker model test: PASSED")


del reranker
gc.collect()

if device == "cuda":
    torch.cuda.empty_cache()

print("\n" + "=" * 65)
print("MODEL SETUP COMPLETED")
print(f"Models saved to: {MODEL_DIR}")
print("=" * 65)


