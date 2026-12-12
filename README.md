# When Do They Fail Together? Face Retrieval vs. Text-Field OCR on Phone-Captured ID Documents

CS 5330 (Pattern Recognition and Computer Vision) course project, Fall 2026.
Rajvi Desai (face retrieval) and Naman Kumar Sahni (text-field OCR, joint analysis).

Identity-verification systems run face retrieval and text-field OCR on the same
phone photo of an ID document. We measure, on the 1,000 phone photos of
[MIDV-2020](https://arxiv.org/abs/2107.00396), whether the two stages fail on the
same photos, and whether each failure is explained by damage to the region of
the card that stage reads. Both pipelines are frozen and off the shelf: **nothing
is trained**.

**Main results** (details in the report):

| | |
|---|---|
| Face top-1 accuracy, clean scan / phone photo | 0.929 / 0.852 |
| OCR character accuracy, clean scan / phone photo | 0.876 / 0.842 |
| Correlation of the two failures, pooled / within condition | 0.125 / 0.019 |
| Glare: photos failing both vs expected by chance | 24 vs 22.6 (no link) |
| Low light: photos failing both vs expected by chance | 8 vs 2.7 (Holm p = 0.013) |
| Within-condition AUC, text-region damage predicting OCR failure | 0.86 |
| Within-condition AUC, face-region damage predicting face failure | 0.57 |

## Quick start: the demo

The demo runs both pipelines on three bundled phone photos (glare on the
portrait, glare on the text, low light) and needs no dataset download.

```bash
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
brew install tesseract          # macOS; Ubuntu: sudo apt install tesseract-ocr
python demo.py
```

Package versions are pinned to the ones we ran (Python 3.12). Our results
used Tesseract 5.5.4; another 5.x release should give close but not
necessarily identical OCR output.

For each photo it prints the face-retrieval result (nearest of the 1,000
template faces, and where the true identity ranks), what Tesseract reads in
every text field next to the ground truth, and the values recorded in our full
run. It saves a picture per photo to `outputs/demo/` with the face box (blue)
and each field box (green if read with at least 80% character accuracy, red if
not). It takes about 10 seconds after the first run.

On first use two things are downloaded automatically, so no weights are hosted
by us:
- the pretrained FaceNet (InceptionResnetV1, VGGFace2) weights, about 110 MB,
  by `facenet-pytorch`;
- the Tesseract language models the three photos need, from
  [tessdata_fast](https://github.com/tesseract-ocr/tessdata_fast).

With the full dataset, any photo can be run:
`python demo.py --data data/raw srb_passport_05 alb_id_42`.

## Repository layout

```
demo.py                     demo on a few photos (see above)
demo/                       3 demo photos + their templates and annotations,
                            face embeddings of all 1,000 templates, make_bundle.py
src/face/retrieve.py        face pipeline: crop the annotated face box, FaceNet
                            embedding, nearest template by cosine similarity
run_clean_scan.py           face pipeline on the clean scans
ocr/                        OCR pipeline
  common.py                 dataset layout, Tesseract language per document type
  rectify.py                homography from the 4 annotated corners to the template
  align.py                  field-box alignment (template matching + neighbour check)
  run_ocr.py                Tesseract on every field of every document
  build_results.py          per-field rows -> one row per photo
  get_tessdata.py           downloads the Tesseract language models
  align_benchmark.py        synthetic benchmark used to calibrate align.py
src/analysis/               joint analysis
  conditions.py             photo index -> capture condition
  correlation.py            merge + point-biserial correlation + 2x2 tables
  outcomes.py               2x2 tables, Fisher/Holm, stratified permutation tests
  bootstrap.py              correlations with within-condition bootstrap intervals
  quality.py                glare/brightness/contrast/sharpness per region
  region_damage.py          which region's damage predicts which failure (AUC)
  followup.py               alignment sensitivity, low-light contrast check
  report_checks.py          remaining numbers quoted in the report
results/                    per-photo results and every analysis table (CSV)
tests/test_align.py         unit tests for the alignment rule
```

## Reproducing all results

### 1. Data

MIDV-2020 is free for research but needs registration; see the
[dataset paper](https://arxiv.org/abs/2107.00396) for access. We use only
`templates.tar`, `scan_upright.tar` and `photo.tar` (6 GB), unpacked to:

```
data/raw/{templates,scan_upright,photo}/images/<doc_type>/NN.jpg
data/raw/{templates,scan_upright,photo}/annotations/<doc_type>.json
```

Set `DATA_ROOT` to use another location. Then download all 11 Tesseract
language models: `python -m ocr.get_tessdata`.

### 2. Pipelines

Run from the repo root (about 10 minutes per OCR source on 8 cores):

```bash
# face retrieval on phone photos and on clean scans
python -c "from src.face.retrieve import build_gallery, run_full_evaluation as run; \
           run('data/raw/photo', build_gallery('data/raw/templates'), 'results/face_results.csv')"
python -c "from src.face.retrieve import build_gallery, run_clean_scan_evaluation as run; \
           run('data/raw/scan_upright', build_gallery('data/raw/templates'), 'results/face_results_clean.csv')"

# OCR on clean scans and phone photos, then one row per photo
python -m ocr.run_ocr --source scan
python -m ocr.run_ocr --source photo
python -m ocr.build_results
```

(`run_clean_scan.py` does the second face step with the paths of our original
data folders.)

### 3. Analysis

```bash
python -m src.analysis.correlation     # results/merged_results.csv, correlation, 2x2 tables
python -m src.analysis.outcomes        # 2x2 tables under all six OCR-failure definitions
python -m src.analysis.bootstrap       # correlations with 95% intervals
python -m src.analysis.quality         # damage per region (needs the photos and scans)
python -m src.analysis.region_damage   # AUC tests
python -m src.analysis.followup        # alignment sensitivity, low-light contrast
python -m src.analysis.report_checks   # remaining report numbers
python tests/test_align.py             # unit tests
```

All tables are written to `results/analysis/`. Random seeds are fixed (5330), so
the numbers match the committed CSVs.

## Method decisions

- **Capture conditions** come from the photo index (`src/analysis/conditions.py`):
  low light and projective distortion have 200 photos each, glare (highlight),
  outdoors and four backgrounds have 100 each.
- **EXIF orientation:** 500 photos carry EXIF rotation and their annotations are
  in the rotated frame, so every image is passed through `ImageOps.exif_transpose`.
- **Face pipeline:** the face is cropped from its annotated box (no detector),
  resized to 160x160 and embedded with InceptionResnetV1 (VGGFace2). The gallery
  is the 1,000 template faces; a query is a hit if its nearest template is its own.
- **OCR pipeline:** each scan or photo is warped onto its template by the
  homography of its four annotated corners. Each text field is read by
  Tesseract 5 (`tessdata_fast`, one language setting per document type),
  grayscale, no thresholding, `--psm 7` (`--psm 10` for single characters).
  Field accuracy is `max(0, 1 - Levenshtein / length)`; a document's accuracy is
  the mean over its fields. All settings were chosen on clean templates only.
- **Field alignment:** a four-corner warp does not flatten a bent card, so a
  template box can miss its text. `ocr/align.py` moves each box to where the
  template's pixels for that field match best (search window 1.5 box heights,
  peak >= 0.5), keeps the move only if it agrees with its 4 nearest neighbours
  (within 1 box height), and otherwise borrows their distance-weighted shift.
  The thresholds were calibrated on synthetic bending of templates
  (`ocr/align_benchmark.py`), never on real photos. Tesseract only reads scan or
  photo pixels; the template is used only to place boxes, so this corrects the
  measurement and is not part of a deployable system.
- **Failure definitions:** face failure = top-1 miss. OCR failure is primarily
  `ocr_drop > 0.20` (clean-scan accuracy minus photo accuracy); because no
  threshold is natural, all results are also reported for drop > 0.10 / 0.30
  and photo accuracy < 0.50 / 0.60 / 0.70.
- **Statistics:** every comparison is made within capture condition, so a
  condition that is hard for both stages cannot create an apparent link:
  correlations with condition means removed and 10,000 bootstrap resamples
  within condition; Fisher exact tests per condition with Holm correction;
  20,000 within-condition permutations for the pooled test.
- **Damage measures** (`src/analysis/quality.py`), per region and relative to
  the same document's clean scan: glare (share of pixels >= 235, a level chosen
  from pixel distributions only), brightness, contrast (log ratio of standard
  deviation) and sharpness (log ratio of Laplacian variance). The region-damage
  tests in `region_damage.py` were fixed before any measure was compared with a
  failure; the per-condition breakdowns and `followup.py` are exploratory.

## Licences and credits

- MIDV-2020 by Bulatov et al. (Smart Engines, FRC CSC RAS, L3i La Rochelle
  University), CC BY-SA 2.5. The demo photos and templates in `demo/data/` are
  from this dataset, unchanged, under the same licence. Documents are mock-ups
  and the faces are artificially generated.
- [facenet-pytorch](https://github.com/timesler/facenet-pytorch) (MIT) and its
  VGGFace2-pretrained InceptionResnetV1 weights.
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) and
  `tessdata_fast` models (Apache 2.0), called through `pytesseract`.
- OpenCV, NumPy, pandas, SciPy, scikit-learn, PyTorch.
