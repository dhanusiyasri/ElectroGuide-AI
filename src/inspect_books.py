
from pathlib import Path
import json
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
BOOK_DIR = ROOT / "data" / "textbooks"
OUTPUT_DIR = ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

books = [
    "Fiore_DC_Electrical_Circuit_Analysis.pdf",
    "Fiore_Semiconductor_Devices.pdf",
]

report = []

for filename in books:
    path = BOOK_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    print("\n" + "=" * 75)
    print(f"TEXTBOOK: {filename}")
    print("=" * 75)

    with pymupdf.open(path) as doc:

        metadata = doc.metadata or {}
        toc = doc.get_toc()

        page_stats = []

        for index, page in enumerate(doc):
            text = page.get_text("text")

            page_stats.append({
                "pdf_page": index + 1,
                "characters": len(text.strip()),
                "words": len(text.split()),
                "images": len(page.get_images())
            })

        empty_pages = [
            p["pdf_page"]
            for p in page_stats
            if p["characters"] == 0
        ]

        low_text_pages = [
            p["pdf_page"]
            for p in page_stats
            if p["characters"] < 100
        ]

        total_words = sum(
            p["words"] for p in page_stats
        )

        info = {
            "filename": filename,
            "title": metadata.get("title"),
            "author": metadata.get("author"),
            "pages": len(doc),
            "total_words": total_words,
            "empty_pages": empty_pages,
            "low_text_pages": low_text_pages,
            "toc_entries": len(toc),
            "table_of_contents": toc,
            "page_statistics": page_stats
        }

        report.append(info)

        print(f"Title: {info['title']}")
        print(f"Author: {info['author']}")
        print(f"Total PDF pages: {len(doc)}")
        print(f"Total extracted words: {total_words:,}")
        print(f"Empty pages: {len(empty_pages)}")
        print(f"Low-text pages: {len(low_text_pages)}")
        print(f"TOC entries: {len(toc)}")

        print("\nFIRST 15 TABLE OF CONTENTS ENTRIES")

        for level, title, page_number in toc[:15]:
            print(
                f"{'  ' * (level - 1)}"
                f"{title} | PDF page {page_number}"
            )

        print("\nSAMPLE PAGE EXTRACTION")

        sample_indices = sorted(set([
            0,
            min(9, len(doc) - 1),
            len(doc) // 4,
            len(doc) // 2,
            (3 * len(doc)) // 4
        ]))

        for index in sample_indices:
            page = doc[index]
            text = page.get_text("text")

            print(f"\n--- PDF PAGE {index + 1} ---")
            print(text[:1000])

output_path = OUTPUT_DIR / "book_inspection.json"

with output_path.open("w", encoding="utf-8") as file:
    json.dump(
        report,
        file,
        indent=2,
        ensure_ascii=False
    )

print("\n" + "=" * 75)
print("DOCUMENT INSPECTION COMPLETED")
print(f"Report saved to: {output_path}")
print("=" * 75)
