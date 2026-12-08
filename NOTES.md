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

## 2026-11-27: Joint analysis, definitions (Naman, to confirm with Rajvi)
- Code: `src/analysis/outcomes.py`, `src/analysis/bootstrap.py`; outputs in `results/analysis/`.
- Face failure = `face_top1_hit == 0`.
- OCR failure, primary = `ocr_drop > 0.20`. Reason: a drop below -0.20 can only be noise and occurs in 1.8% of photos, a drop above 0.20 in 17.6%. Reported alongside: drop > 0.10, drop > 0.30, accuracy < 0.50 / 0.60 / 0.70. **The primary was fixed after earlier previews at 0.20 had been seen**, so always report all six.
- Intervals: 10,000 bootstrap resamples of photos, seed 5330, percentile 95%. "Within condition" removes each condition's mean from both variables and resamples inside conditions.
- Tables with an expected "both" count below 5 are flagged `sparse`; their intervals and zeros are not findings.

## 2026-11-27: Where the damage falls, plan written before looking at any outcome link
- Question: do face and OCR fail on different photos because damage lands on different parts of the card?
- Regions, on the rectified (template-frame) image: the template `face` box, and every scored text-field box. Same boxes on the photo and on the clean scan of the same document.
- Measures per region, each relative to the clean scan: `glare` = share of pixels >= 235, minus the same on the scan; `bright` = mean grey difference; `contrast` = log ratio of grey std; `sharp` = log ratio of Laplacian variance. Geometry per photo: card size in photo pixels, tilt (largest corner deviation from 90 degrees).
- The glare cutoff 235 was chosen from pixel values only (scans have ~0.03-0.2% of pixels that bright; highlight photos clearly more), not from failures.
- No pixel similarity to the template is used: for the face region that would nearly repeat the retrieval itself.
- Tests: (1) within condition, are face-region and text-region damage correlated? (2) cross-validated logistic regression (condition only; + face-region; + text-region; + both; + geometry) predicting face failure and OCR failure, compared by AUC with bootstrap intervals; the hypothesis predicts face-region measures help the face task more than text-region ones, and the reverse for OCR. (3) field level: within the same photo, do more damaged fields lose more accuracy than their own scan? Intervals resample photos.
- Measures need the clean scan, so they explain failures but are not a deployable quality gate.

## 2026-11-27: First analysis results (preliminary until the OCR-failure definition is agreed)
Run: `python -m src.analysis.outcomes`, `python -m src.analysis.bootstrap`, `python -m src.analysis.quality`, `python -m src.analysis.region_damage` (`PYTHONPATH=.`).

### Do the same photos fail?
- Pooled r(face failure, OCR drop) = +0.063, 95% CI [+0.006, +0.125]. Without highlight: 0.000. Within condition: -0.025 [-0.075, +0.028].
- Primary definition: 36 photos fail both; 26 expected if unrelated across all photos, 37 expected when compared within condition (permutation p = 0.79). No definition shows more overlap than chance within condition (drop > 0.30 shows less: 20 vs 27, p = 0.05).
- The pooled link is significant for 3 of 6 definitions only. Most per-condition tables are sparse (expected "both" < 5); the negative intervals for cloth_bg and keyboard_bg come from zero overlap among 8-12 face failures and are not findings.

### Where does the damage fall?
- Test 1 (planned): face-region and text-region damage go together within a condition (r: brightness 0.67, sharpness 0.68, contrast 0.34, glare 0.32). So location cannot be the whole explanation.
- Test 2 (planned), within-condition AUC. Face failure: face region 0.57, text region 0.46 (difference 0.11 [0.03, 0.18]; weak, and a below-0.5 score for uninformative features can overstate the gap). OCR failure: text region 0.78, face region 0.59 (difference 0.19 [0.13, 0.25]).
- Test 3 (planned): within a photo, brighter / more glared / blurrier fields lose more accuracy (r 0.31 / 0.19 / -0.22; in highlight 0.66 / 0.42 / -0.51). Fields with <=1% extra glare: photo accuracy 0.78; with >50%: 0.14 (scan 0.87).
- Exploratory (added after the plan), highlight photos: face failure is ranked by face-region brightness (AUC 0.86) and glare (0.86), not by text-region brightness (0.48) or glare (0.53). Failed faces: face region +54 grey levels over the scan, successful: -6; text region +17 in both groups. OCR failure leans the other way (text brightness 0.72 vs face 0.56). Based on 31 face failures.
- Exploratory, outside highlight (117 face failures): no measure on either region predicts face failure (AUC 0.45-0.55). OCR failure is still predicted by text contrast and sharpness (0.78 and 0.70 in the "less is worse" direction).
- Fixed during the work: pooling predictions across cross-validation folds biased AUC (the condition-only model scored 0.19 inside conditions). Pairs are now only compared inside a fold.
- Open: what causes face failures outside highlight? Needs the clean-scan face baseline (does the same document already fail on its scan?).

## 2026-11-27 (later): CORRECTION, field boxes are often off target on phone photos
- Found while making example figures: bent or tilted cards (passport pages especially) are not flattened by the 4-corner warp, so template field boxes can miss the text.
- Diagnostic (template-matching around each box, `outputs/diagnostics/`, indicative only): photo fields 73% on target, 21% shifted by > 25% of the box size, 7% unsure (scans: 90% / 10% / 0%). Mean accuracy drop: on target 0.009, shifted 0.21, unsure 0.55. Outside highlight, 80 of 104 OCR failures have >= 30% of fields shifted.
- Consequences: `results/ocr_results.csv` mixes alignment error with capture damage. **Do not quote** the per-condition OCR drops, the "no link between the same photos" result, or "outside glare OCR failures follow blur and low contrast" until alignment is fixed and everything is re-run.
- Indicative only: leaving shifted fields out, projective_dist drop 0.078 -> 0.041, outdoors 0.084 -> 0.054; within-condition r -0.025 -> +0.026 (on-target fields only: +0.072). On-target fields, within photo: contrast / sharpness r about -0.04 / -0.03 (was -0.11).
- Not affected: face results, and the glare portrait finding (re-measured on each image's own face box: AUC 0.86 brightness, +54 vs -6 grey levels).

## 2026-12-06: Field alignment added, everything re-run (supersedes the 11-27 OCR numbers and the CORRECTION above)
Run order (`PYTHONPATH=.`): `python -m ocr.run_ocr --source scan|photo|template`, `python -m ocr.build_results`, then `src.analysis.quality`, `outcomes`, `bootstrap`, `region_damage`, `followup`. Old per-field files and the old `ocr_results.csv` are in `outputs/before_alignment/` (not committed). `ocr_results.csv` changes, so Rajvi needs to re-merge.

### What changed
- New `ocr/align.py`: each template field box is moved to where its text sits on the rectified image. Template matching (normalised correlation) of the template's own pixels in a window of 1.5 box heights; a shift is trusted if the peak is >= 0.5 and it agrees (within 1.0 box height, at least 6 px) with the median of the 4 nearest trusted fields; other fields borrow the distance-weighted shift of their nearest trusted fields. One rule, identical for scans and photos. Per-field shift, peak and status are saved in the OCR field files.
- What it uses: the template image is used only to locate a box, never read as text, and Tesseract only sees the scan/photo. It does need the template, so this is a fix to the measuring instrument, not a deployable pipeline. Say this in the report.
- Calibration used no outcomes: tolerance and peak threshold were chosen on synthetic bending (templates warped with a known smooth displacement of 12-20 px, then blurred / low contrast / noisy / glared). Across six degradations, the share of fields within 0.25 box heights of the truth went from 0.69-0.78 to 0.97-0.99 at 12 px of bend and from 0.34-0.44 to 0.85-0.92 at 20 px (`python -m ocr.align_benchmark --amps 12 20 --docs 3`). A 200-document real-data check (every 5th photo, all conditions) showed photo accuracy 0.757 -> 0.820, scan 0.847 -> 0.870. Nothing was tuned on it, and it was not used to choose settings.
- `quality.py` now measures text in each image's own aligned box and the face in each image's own annotated face box carried into the template frame (before: template boxes on both).
- Tests: `python tests/test_align.py`.
- Full run: scan fields 100% matched; photo fields 93.4% matched, 5.9% borrowed, 0.7% no shift. Mean photo accuracy 0.777 -> 0.842, scan 0.855 -> 0.876 (template upper bound 0.922). Photos with OCR drop > 0.20: 176 -> 97. Seven photos have drop < -0.2 (photo reads better than its own scan).

### OCR damage by condition (mean drop, scan minus photo)
highlight 0.33; low_light 0.05; projective_dist 0.00; outdoors -0.01; cloth_bg -0.01; keyboard_bg -0.02; table_bg -0.02; text_docs_bg -0.03. Only highlight and low light cost OCR much. The earlier per-condition drops for projective_dist (0.08) and outdoors (0.08) were mostly misaligned boxes.

### Do the same photos fail? (primary: OCR failure = drop > 0.20; 148 face failures, 97 OCR failures)
- Pooled r(face failure, OCR drop) = +0.125 [+0.054, +0.201]; within condition +0.019 [-0.046, +0.088]; within condition and doc type +0.015 [-0.048, +0.082]. The pooled link is mostly "hard conditions are hard for both".
- Both fail: 32; expected 14.4 pooled, 26.5 within condition (permutation p = 0.046), 27.4 within condition and doc type (p = 0.065). Across the six failure definitions the within-condition p ranges 0.03 to 1.0 (drop > 0.30: 0.71, acc < 0.50: 1.0). Treat as a weak or absent overall link that depends on the definition, not as a finding.
- Highlight: both 24, expected 22.6 (p = 0.63); OCR fails in 73 of 100 and face in 31, so overlap is what chance gives. r = +0.02 [-0.17, +0.21].
- **Low light is the one condition with more overlap than chance**: both 8, expected 2.7 (Fisher Holm p = 0.013; same direction under all six definitions, Holm-significant for drop > 0.10 and acc < 0.70 as well; not for drop > 0.30, acc < 0.50, acc < 0.60). It holds within document type (8 vs 3.6, p = 0.006). The 8 photos are all passports (aze, grc, lva, srb), the types that account for all low-light OCR failures. Not a pre-planned subgroup finding beyond the 8-condition table.
- Sensitivity (`followup.py`): using only fields whose box was matched directly (994 photos, 43 OCR failures, biased toward easy fields) gives both 16 vs 11.1 (p = 0.073), r = +0.038 [-0.032, +0.112]. Same conclusion.

### Where does the damage fall? (planned tests)
- Test 1: face-region and text-region damage go together within a condition (r: brightness 0.65, sharpness 0.67, contrast 0.28, glare 0.33).
- Test 2, within-condition AUC. OCR failure: text region 0.86, face region 0.72 (difference -0.14 [-0.24, -0.05]), geometry alone 0.64. Face failure: face region 0.57, text region 0.48 (difference 0.09 [0.02, 0.16]), geometry 0.44.
- Test 3: within a photo, fields with more glare / brightness lose more, with more contrast / sharpness lose less (r +0.22 / +0.30 / -0.20 / -0.20; highlight 0.44 / 0.67 / -0.45 / -0.55). Fields with <= 1% extra glare lose 0.02; > 50% extra glare lose 0.74.
- Exploratory: in highlight, face failure follows face-region brightness (AUC 0.85) and glare (0.82), not text-region (0.49, 0.54); OCR failure follows text-region brightness (0.74). Outside highlight (117 face failures), no measure predicts face failure (AUC 0.47-0.53). OCR failure outside highlight follows text sharpness (0.20) and contrast (0.12), i.e. blur and low contrast, now with aligned boxes. Face failures outside highlight are still unexplained.
- Low light (exploratory, n = 200, 32 face and 17 OCR failures): contrast loss goes with both failures (face-region contrast AUC 0.36 for face failure [0.26, 0.47], 0.13 for OCR failure [0.08, 0.18]); the photos that fail both are the flattest. Compared within groups of similar contrast loss, the expected both count rises from 2.7 to 3.9-4.3 but 8 are observed (p = 0.01-0.02), so contrast loss accounts for about half of the excess, not all of it.

### Reading of the results so far
- Failures look mostly independent when damage is local (glare on the portrait vs on the text) and overlap when a global capture problem hits the whole card (dim light flattening the card), but the low-light part rests on 8 photos.
- Still open: clean-scan face baseline (does a face already fail on its scan?), why face failures outside highlight happen, error-analysis montages, a rebuilt blur/contrast example figure.
