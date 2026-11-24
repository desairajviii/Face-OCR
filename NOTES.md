# NOTES (decisions and reasons, append only)

## 2026-11-22/23: Data and OCR branch (Naman)

### Data
- Downloaded only `templates.tar`, `scan_upright.tar`, `photo.tar` (6.0 GB) from the MIDV-2020 server; md5 checked against `md5.txt`. Skipped clips (video), `scan_rotated`, and the `.tif` archives. Server listing sums to about 98 GB, not the 124 GB on the dataset page.
- Layout: `<DATA_ROOT>/{templates,scan_upright,photo}/images/<CODE>/NN.jpg` and `annotations/<CODE>.json` (VIA). `DATA_ROOT` defaults to `data/raw`.
- 1,000 images in each part, 100 per document type, same file names everywhere.
- **Photos per condition are not ~125 each.** low_light 200, projective_dist 200, and 100 each for keyboard_bg, outdoors, table_bg, cloth_bg, text_docs_bg, highlight. (Index ranges from the dataset readme, identical to `src/analysis/conditions.py`.) The proposal's "roughly 125 per condition" should be corrected in the report.
- Templates carry one rectangle per text field with the ground-truth `value`. Scans and photos carry only `face` (rect) and `doc_quad` (4-point polygon, order TL, TR, BR, BL).
- **EXIF:** 500 of the 1,000 photos have EXIF orientation 6 (the Samsung ranges). Their annotations are in the EXIF-rotated frame. Any code that reads photos must apply `ImageOps.exif_transpose` first. `src/face/retrieve.py` does not, and the committed `results/face_results.csv` shows 0/500 hits on those photos vs 424/500 on the rest. Face results must be re-run before any correlation is computed.
- Clean baseline = `scan_upright` (the rotated scans are not used).

### OCR pipeline (`ocr/`)
- Rectify: perspective warp of the image onto the template frame using `doc_quad`; template field boxes are then used as crop windows. Validated visually and by correlation with the template on all 2,000 scans and photos (0 errors).
- Fields scored: every text region with a non-empty ground-truth value; `face`, `photo`, `signature` excluded. Whitespace collapsed; case and diacritics kept.
- Metric: per-field character accuracy = clip(1 - Levenshtein / len(truth), 0, 1); averaged over fields per document. Empty-truth fields are skipped (not counted).
- Tesseract 5.5.4 with `tessdata_fast` 4.1.0 models in `data/tessdata` (11 languages). Language per document type: alb sqi, aze aze+eng, esp spa, est est, fin fin, grc ell+eng, lva lav, rus rus, srb srp_latn, svk slk. Same for scans and photos.
- Settings (identical for all sources): grayscale, no thresholding, `--psm 7`; box aspect (w/h) < 1.2 uses `--psm 10` (single character); aspect < 0.3 means rotated text, rotated upright (direction per field calibrated on templates: rus number ccw, est number3 cw, fin birth_date_22 ccw). Crop = box + 3 px real context + 20 px constant border (crop median grey).
- Calibrated on clean **templates only** (first 5 docs per type), never on photos: replicated border (rejected, streaks on glyphs touching the box edge) vs constant border; pad {0,3,6} x border {10,20,30}; upscaling to min text height 40/64 px (rejected, it lowered accuracy). Clean-template mean char accuracy went 0.763 (first version) to 0.930 (final).
- Known limits: `esp_id/name_code` ground truth is a faint ghost image behind the printed digits (unreadable by design); `fin_id/birth_date_22` has an 8 px wide annotation box; `aze_passport` photo quads are slightly imprecise in places. These fields contribute a floor of ~0 in both clean and photo accuracy.

### OCR results (first full run, 2026-11-23)
- Full run: 1,000 documents x 3 sources (template, scan_upright, photo), 13,393 scored fields each, about 8 min per source on 8 cores. Output: per-field rows in `outputs/ocr_fields_<source>.csv` (gitignored), one row per photo in `results/ocr_results.csv` (tracked, 1,000 rows, no missing values). The summary file is in `results/` next to `face_results.csv`, not `outputs/` as `NAMAN_TASKS.md` says, because it is small, derived and has to be shared.
- Mean field character accuracy: template 0.922, scan 0.850, photo 0.763. Per-photo means: clean 0.855, photo 0.777, drop 0.078.
- Mean `ocr_drop` per condition: highlight 0.336 (by far the largest), outdoors 0.084, low_light 0.082, projective_dist 0.078, cloth_bg 0.026, text_docs_bg 0.019, keyboard_bg 0.016, table_bg -0.021.
- EXIF check: photos with orientation 6 vs without give similar OCR accuracy (0.781 vs 0.774), so the rotation handling is consistent.
- **Caveat on `ocr_drop`:** the clean baseline is a scan, and scans are noisier than templates (card is about 1,000 px wide in the scan, upscaled to the template frame). 36.8% of photos have a negative drop, and per-document scan accuracy varies (e.g. alb_id_01: scan 0.50, photo 0.90). Per-condition means are stable; per-photo drops carry noise from the scan baseline. Decide with Rajvi whether the failure threshold for the 2x2 tables is on `ocr_drop` or on `ocr_char_acc`, and show sensitivity.
- Open: the face results must be re-run with EXIF rotation before the join (see Data section).
