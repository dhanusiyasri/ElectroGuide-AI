"""Local textbook retrieval. Run python src/retrieval.py --build to create the index."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from collections import defaultdict
import numpy as np
import faiss
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / 'data/processed/chunks.jsonl'
INDEX = ROOT / 'indexes/textbooks.faiss'
META = ROOT / 'indexes/manifest.json'
EMBED = ROOT / 'models/bge-small-en-v1.5'
RERANK = ROOT / 'models/bge-reranker-base'
PREFIX = 'Represent this sentence for searching relevant passages: '

STOP_WORDS = set("a an the is are was were be been being of in on at to for from by with as and or what which how why does do did can could would should it its this that these those".split())
def tokenize(text):
    text = text.casefold().replace('’', "'")
    text = re.sub(r"\b(ohm|kirchhoff|thevenin|thévenin|norton)'s\b", r"\1", text)
    text = text.replace('thévenin', 'thevenin')
    return [word for word in re.findall(r'\w+', text) if word not in STOP_WORDS]

def unique_pages(order, chunks):
    seen = set()
    result = []
    for i in order:
        key = (chunks[i]['document_id'], chunks[i]['pdf_page'])
        if key not in seen:
            seen.add(key)
            result.append(i)
    return result

def passage(c):
    return f"{c['title']} | {c['section']}\n{c['text']}"

def read_chunks():
    raw = CHUNKS.read_bytes()
    rows = [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()]
    if not rows or len({c['chunk_id'] for c in rows}) != len(rows):
        raise ValueError('Empty corpus or duplicate chunk IDs')
    return rows, hashlib.sha256(raw).hexdigest()

def rrf(rankings, k=60, weights=None):
    scores = defaultdict(float)
    for ranking, weight in zip(rankings, weights or [1.0] * len(rankings)):
        for rank, idx in enumerate(dict.fromkeys(ranking), 1):
            scores[int(idx)] += weight / (k + rank)
    return sorted(scores, key=lambda i: (-scores[i], i)), scores

class Retriever:
    def __init__(self, build=False):
        self.chunks, digest = read_chunks()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.embedding = SentenceTransformer(str(EMBED), device=self.device)
        self.reranker = None
        self.passages = [passage(c) for c in self.chunks]
        self.bm25 = BM25Okapi([tokenize(p) for p in self.passages])
        if build:
            vectors = self.embedding.encode(self.passages, batch_size=16, normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True)
            vectors = np.ascontiguousarray(vectors, dtype=np.float32)
            if vectors.shape != (len(self.chunks), 384) or not np.isfinite(vectors).all():
                raise ValueError('Unexpected embedding output')
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)
            INDEX.parent.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self.index, str(INDEX))
            META.write_text(json.dumps({'sha256': digest, 'count': len(self.chunks), 'dimension': 384, 'model': EMBED.name}, indent=2), encoding='utf-8')
        else:
            manifest = json.loads(META.read_text(encoding='utf-8'))
            if manifest != {'sha256': digest, 'count': len(self.chunks), 'dimension': 384, 'model': EMBED.name}:
                raise ValueError('Corpus or model configuration changed; run with --build')
            self.index = faiss.read_index(str(INDEX))
        if self.index.ntotal != len(self.chunks) or self.index.d != 384:
            raise ValueError('Index shape mismatch; rebuild')

    def search(self, query, mode='advanced', top_k=5):
        if mode not in ('vector', 'hybrid', 'advanced') or not query.strip() or not 1 <= top_k <= 15:
            raise ValueError('Invalid query, mode or top_k')
        q = self.embedding.encode([PREFIX + query], normalize_embeddings=True, convert_to_numpy=True)
        distances, ids = self.index.search(np.ascontiguousarray(q, dtype=np.float32), min(30, len(self.chunks)))
        vector_ids = [int(i) for i in ids[0] if i >= 0]
        vector_scores = dict(zip(vector_ids, map(float, distances[0])))
        if mode == 'vector':
            order, scores = vector_ids, vector_scores
        else:
            words = tokenize(query)
            bm_scores = self.bm25.get_scores(words)
            # Exclude documents with no lexical overlap, including arbitrary zero-score ties.
            terms = set(words)
            candidates = [i for i, freqs in enumerate(self.bm25.doc_freqs) if terms.intersection(freqs)]
            bm_ids = sorted(candidates, key=lambda i: (-bm_scores[i], i))[:30]
            order, scores = rrf([vector_ids, bm_ids], weights=[0.8, 0.2])
            if mode == 'advanced':
                # Preserve the strongest semantic candidates; use fused ranking for the rest.
                order = list(dict.fromkeys(vector_ids[:5] + order))
                order = unique_pages(order, self.chunks)[:15]
                if self.reranker is None:
                    self.reranker = CrossEncoder(str(RERANK), device=self.device, max_length=512)
                values = np.asarray(self.reranker.predict([(query, self.passages[i]) for i in order], batch_size=8, show_progress_bar=False)).reshape(-1)
                if len(values) != len(order) or not np.isfinite(values).all():
                    raise ValueError('Invalid reranker scores')
                scores = dict(zip(order, map(float, values)))
                # Retain raw cross-encoder relevance as the returned score (RAG gate).
                # Blend ordinal rankings, not incompatible raw score scales.
                cross_order = sorted(order, key=lambda i: -scores[i])
                semantic_order = sorted(order, key=lambda i: -vector_scores.get(i, -1.0))
                order, _ = rrf([semantic_order, cross_order], weights=[0.55, 0.45])
            else:
                order = unique_pages(order, self.chunks)
        return [dict(self.chunks[i], rank=rank, score=float(scores[i]), retrieval_mode=mode) for rank,i in enumerate(order[:top_k],1)]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--build', action='store_true')
    p.add_argument('--query')
    p.add_argument('--mode', choices=['vector','hybrid','advanced','all'], default='all')
    args = p.parse_args()
    engine = Retriever(build=args.build)
    print(f'Index ready: {engine.index.ntotal} vectors, {engine.index.d} dimensions; device={engine.device}')
    if args.query:
        for mode in (['vector','hybrid','advanced'] if args.mode == 'all' else [args.mode]):
            start = time.perf_counter()
            results = engine.search(args.query, mode)
            print(f'\n{mode.upper()} ({time.perf_counter()-start:.3f}s, includes first model load if needed)')
            for r in results:
                print(f"{r['rank']}. {r['document_id']} | PDF page {r['pdf_page']} | {r['section']} | score={r['score']:.4f}")
                print(' '.join(r['text'].split())[:220])

if __name__ == '__main__':
    main()
