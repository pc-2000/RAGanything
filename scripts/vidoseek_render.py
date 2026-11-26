"""Render source PDFs to budgeted page JPEGs; runs in bundled PDF runtime."""
import argparse, json
from pathlib import Path
import pypdfium2 as pdfium

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    for path in sorted(a.source.glob('*.pdf')):
        pdf = pdfium.PdfDocument(str(path))
        folder = a.output / path.stem
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(len(pdf)):
            target = folder / f'{i+1:03d}.jpg'
            if target.exists(): continue
            page = pdf[i]
            scale = min(1600 / max(page.get_size()), 2.0)
            image = page.render(scale=scale).to_pil().convert('RGB')
            image.save(target, quality=90)
            page.close()
        print('RENDERED', path.name, len(pdf), flush=True)
        pdf.close()

if __name__ == '__main__': main()
