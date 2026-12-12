"""Download the Tesseract language models used by the OCR pipeline.

The models are Tesseract's own tessdata_fast files (Apache 2.0), fetched from
https://github.com/tesseract-ocr/tessdata_fast into data/tessdata/ (or
$TESSDATA_PREFIX). Files that are already present are skipped.

Run from the repo root:  python -m ocr.get_tessdata            (all 11 languages)
                         python -m ocr.get_tessdata aze srp_latn (only these)
"""
import sys
import urllib.request

from ocr.common import LANG, TESSDATA_DIR

URL = "https://github.com/tesseract-ocr/tessdata_fast/raw/main/{}.traineddata"
ALL = sorted({lang for spec in LANG.values() for lang in spec.split("+")})


def ensure(langs=ALL):
    TESSDATA_DIR.mkdir(parents=True, exist_ok=True)
    for lang in langs:
        path = TESSDATA_DIR / f"{lang}.traineddata"
        if path.exists():
            continue
        print(f"downloading {lang}.traineddata ...", flush=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URL.format(lang), tmp)
        tmp.rename(path)


if __name__ == "__main__":
    ensure(sys.argv[1:] or ALL)
    print("Tesseract models in", TESSDATA_DIR)
