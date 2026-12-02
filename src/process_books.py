"""Build page-preserving textbook chunks. Run: python src/process_books.py"""
import hashlib
import json
import re
from pathlib import Path
import pymupdf

BOOKS = [
    ('dc', 'Fiore_DC_Electrical_Circuit_Analysis.pdf', 'DC Electrical Circuit Analysis: A Practical Approach', '1.0.14', 10, 374),
    ('semi', 'Fiore_Semiconductor_Devices.pdf', 'Semiconductor Devices: Theory and Application, 2E', '2.0.10', 14, 485),
]
ROOT = Path(__file__).resolve().parents[1]
SIZE, OVERLAP = 220, 40
HEADING = re.compile(r'^(\d{1,2})\.(\d{1,2})\s+([A-Z][^\n]{2,100})$')

def clean_lines(text, page):
    lines = [re.sub(r'[\t ]+', ' ', s).strip() for s in text.splitlines()]
    while lines and not lines[-1]:
        lines.pop()
    if lines and lines[-1] == str(page):
        lines.pop()
    out = []
    for line in lines:
        if line and (not out or line != out[-1]):
            out.append(line)
    return out

def windows(lines):
    # Keep line breaks, including the extracted layout of mathematical expressions.
    tokens = re.findall(r'\S+|\n', '\n'.join(lines))
    start = 0
    while start < len(tokens):
        end, words = start, 0
        while end < len(tokens) and words < SIZE:
            words += tokens[end] != '\n'
            end += 1
        text = ' '.join(tokens[start:end]).replace(' \n ', '\n').strip()
        if text:
            yield text
        if end == len(tokens):
            break
        back, count = end, 0
        while back > start and count < OVERLAP:
            back -= 1
            count += tokens[back] != '\n'
        start = max(start + 1, back)

def build(book_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    chunks, manifest, pages = [], [], []
    for doc_id, filename, title, version, first, expected in BOOKS:
        path = book_dir / filename
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        chapter, section = None, 'Unclassified'
        n = len(chunks)
        with pymupdf.open(path) as doc:
            if len(doc) != expected:
                raise ValueError(f'{filename}: expected {expected} pages, got {len(doc)}')
            actual_headings = {(p, re.sub(r'\s+', ' ', t).strip()) for _, t, p in doc.get_toc() if p >= first}
            for page in doc:
                p = page.number + 1
                raw = page.get_text('text')
                lines = clean_lines(raw, p)
                pages.append(dict(document_id=doc_id,pdf_page=p,text=raw))
                if p < first:
                    continue
                # Do not carry the final chapter heading into appendix content.
                blocks, current = [], []
                for line in lines:
                    m = HEADING.fullmatch(line)
                    # Numbered headings are checked against actual-page bookmarks.
                    if m and ((p, line) in actual_headings or raw.count(line) >= 2) and int(m[1]) <= (10 if doc_id == 'dc' else 17):
                        if current:
                            blocks.append((chapter, section, current)); current=[]
                        chapter, section = int(m[1]), line
                    elif re.match(r'^Appendix\s+[A-F]\b', line, re.I):
                        if current:
                            blocks.append((chapter, section, current)); current=[]
                        chapter, section = None, line
                    current.append(line)
                if current:
                    blocks.append((chapter, section, current))
                i = 0
                for ch, sec, block in blocks:
                    for text in windows(block):
                        if len(text.split()) < 5:
                            continue
                        i += 1
                        chunks.append(dict(chunk_id=f'{doc_id}_p{p:04d}_c{i:03d}',document_id=doc_id,filename=filename,title=title,author='James M. Fiore',version=version,chapter=ch,section=sec,pdf_page=p,text=text,word_count=len(text.split())))
            manifest.append(dict(document_id=doc_id,filename=filename,title=title,version=version,sha256=digest,pages=len(doc),chunks=len(chunks)-n))
    assert len({c['chunk_id'] for c in chunks}) == len(chunks)
    assert all(c['text'].strip() and c['pdf_page'] > 0 for c in chunks)
    for name, rows in [('chunks.jsonl',chunks),('pages.jsonl',pages)]:
        with (output/name).open('w',encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row,ensure_ascii=False)+'\n')
    report = {'documents':manifest,'total_pages':len(pages),'total_chunks':len(chunks),'indexed_pages':len({(c['document_id'],c['pdf_page']) for c in chunks}),'unclassified_chunks':sum(c['section']=='Unclassified' for c in chunks),'chunk_words_min':min(c['word_count'] for c in chunks),'chunk_words_max':max(c['word_count'] for c in chunks),'chunk_words_mean':round(sum(c['word_count'] for c in chunks)/len(chunks),2)}
    (output/'processing_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    return report

if __name__ == '__main__':
    build(ROOT/'data'/'textbooks', ROOT/'data'/'processed')
