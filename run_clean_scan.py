from src.face.retrieve import build_gallery, run_clean_scan_evaluation

gallery = build_gallery("data/midv2020/templates_extracted")
run_clean_scan_evaluation("data/scan_upright_extracted", gallery, "results/face_results_clean.csv")