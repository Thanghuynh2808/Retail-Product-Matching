import argparse
from pathlib import Path
import time
import cv2
import torch

from src.preprocessing import apply_clahe, preprocess_image_for_onnx
from src.utils import get_class_color, load_model, logger
from src.feature_extraction import extract_fetures, batch_extract_dino_features, aggregate_support_features
from src.matching import matrix_matching, run_fast_hybrid_matching


def parse_args():
	"""Parses command-line arguments."""
	BASE_DIR = Path(__file__).resolve().parent
	TEST_DIR = BASE_DIR / "data" / "test_images"
	SUPPORT_DIR = BASE_DIR / "data" / "support_images"
	OUTPUT_DIR = BASE_DIR / "data" / "result_images"
	YOLO_MODEL_PATH = BASE_DIR / "weights" /'yolo'/ "best.pt"

	parser = argparse.ArgumentParser(description="Hybrid Retail Product Matching Pipeline (ONNX)")
	parser.add_argument("--support_dir", type=str, default=str(SUPPORT_DIR), help="Directory for support images")
	parser.add_argument("--test_dir", type=str, default=str(TEST_DIR), help="Directory for test images")
	parser.add_argument("--output_dir", type=str, default=str(OUTPUT_DIR), help="Directory to save results")
	parser.add_argument("--yolo_path", type=str, default=str(YOLO_MODEL_PATH), help="Path to YOLO model weights")
	parser.add_argument("--yolo_conf", type=float, default=0.25, help="YOLO confidence threshold")
	parser.add_argument("--top_k", type=int, default=3, help="Top-K candidates per query for LightGlue verification")
	parser.add_argument("--dino_thresh", type=float, default=0.7, help="DINO similarity threshold for filtering")
	parser.add_argument("--lg_norm_thresh", type=float, default=0.15, help="LightGlue normalized match threshold")
	parser.add_argument("--lg_min_inliers", type=int, default=17, help="LightGlue minimum absolute inliers threshold")
	parser.add_argument("--batch_size", type=int, default=32, help="Batch size for inference")
	parser.add_argument("--alpha", type=float, default=0.2, help="Weight for DINO score")
	parser.add_argument("--beta", type=float, default=0.8, help="Weight for LightGlue score")
	parser.add_argument("--dino_high_conf_threshold", type=float, default=0.92, help="DINO high confidence threshold to skip LightGlue verification")
	parser.add_argument("--skip_lg_inliers_value", type=int, default=999, help="Dummy inliers value when skipping LightGlue (high DINO confidence)")

	return parser.parse_args()


def detect_and_match_optimized(test_image_path, support_db, yolo_model, dinov3_processor, dinov3_model,
							   sp_session, lg_session, device,
							   conf_threshold, top_k, iou_threshold, dino_threshold, lg_norm_threshold, lg_min_inliers, batch_size,
							   alpha=0.3, beta=0.7, dino_high_conf_threshold=0.92, skip_lg_inliers_value=999):
	start_time = time.time()
	timing_info = {}

	required_keys = ['gallery_matrix', 'sp_features', 'class_names']
	if not all(key in support_db for key in required_keys):
		missing = [k for k in required_keys if k not in support_db]
		logger.error(f"Invalid support_db structure. Missing keys: {missing}")
		return None, None, [], [], 0, {}

	total_weight = alpha + beta
	if total_weight > 0:
		alpha_norm = alpha / total_weight
		beta_norm = beta / total_weight
	else:
		logger.warning("Both alpha and beta are zero, using default 0.3/0.7")
		alpha_norm, beta_norm = 0.3, 0.7

	img = cv2.imread(test_image_path)
	if img is None:
		logger.error(f"Failed to load image from {test_image_path}")
		return None, None, [], None, time.time() - start_time, timing_info
	annotated_img = img.copy()

	try:
		results = yolo_model(str(test_image_path), conf=conf_threshold, iou=iou_threshold, verbose=False)[0]
	except Exception as e:
		logger.error(f"YOLO detection failed: {e}")
		return img, annotated_img, [], None, time.time() - start_time, timing_info

	if not results.boxes:
		logger.info("No detections found by YOLO")
		return img, annotated_img, [], results, time.time() - start_time, timing_info

	boxes = results.boxes.xyxy.cpu().numpy()
	logger.info(f"Found {len(boxes)} detections")

	# 2. Extract Crops
	crops_clahe = []
	valid_boxes = []
	for box in boxes:
		x1, y1, x2, y2 = map(int, box)
		if (x2 - x1) < 10 or (y2 - y1) < 10:
			continue
		crop = img[y1:y2, x1:x2]
		if crop.size > 0:
			crops_clahe.append(apply_clahe(crop))
			valid_boxes.append((x1, y1, x2, y2))

	if not crops_clahe:
		return img, annotated_img, [], results, time.time() - start_time, timing_info

	# 3. Extract Query Features (DINO + SuperPoint)
	query_dino = batch_extract_dino_features(crops_clahe, dinov3_processor, dinov3_model, device, batch_size)
	if query_dino is None:
		logger.error("Failed to extract DINO features")
		return img, annotated_img, [], results, time.time() - start_time, timing_info

	query_sp = []
	sp_in_name = sp_session.get_inputs()[0].name
	for idx, crop in enumerate(crops_clahe):
		img_tensor, nw, nh = preprocess_image_for_onnx(crop)
		if img_tensor is not None:
			try:
				outs = sp_session.run(None, {sp_in_name: img_tensor})
				if len(outs) >= 3 and outs[0].shape[0] > 0 and outs[2].shape[0] > 0:
					query_sp.append({'keypoints': outs[0], 'descriptors': outs[2], 'width': nw, 'height': nh})
				else:
					logger.warning(f"Empty SuperPoint output for crop {idx}")
					query_sp.append(None)
			except Exception as e:
				logger.warning(f"SuperPoint extraction failed for crop {idx}: {e}")
				query_sp.append(None)
		else:
			logger.warning(f"Preprocessing failed for crop {idx}")
			query_sp.append(None)

	# 4. Matrix Matching (DINO)
	candidates_per_query = matrix_matching(query_dino, support_db, top_k, dino_threshold)

	total_verifications = 0
	all_matches = []

	safe_batch_size = min(batch_size, 32)

	for i, candidates in enumerate(candidates_per_query):
		x1, y1, x2, y2 = valid_boxes[i]
		if not candidates or not query_sp[i]:
			continue

		query_feat = query_sp[i]
		supports_to_verify = []
		job_meta = []
		best_res = {'score': 0, 'class': "Unknown", 'lg': 0, 'inliers': 0, 'dino_score': 0.0}

		class_groups = {}
		for idx, name, score in candidates:
			class_groups.setdefault(name, []).append((idx, score))

		for name, items in class_groups.items():
			for idx, score in items[:2]:
				if score >= dino_high_conf_threshold:
					h_score = alpha_norm * score + beta_norm * 1.0
					if h_score > best_res['score']:
						best_res.update({'score': h_score, 'class': name, 'lg': 1.0, 'inliers': skip_lg_inliers_value, 'dino_score': score})
				else:
					if idx < len(support_db['sp_features']):
						supports_to_verify.append(support_db['sp_features'][idx])
						job_meta.append((name, score))

		if supports_to_verify:
			total_verifications += len(supports_to_verify)
			lg_results = run_fast_hybrid_matching(query_feat, supports_to_verify, lg_session, batch_size=safe_batch_size)

			for k, (inliers, min_kpts) in enumerate(lg_results):
				cls_name, d_score = job_meta[k]
				lg_score = inliers / min_kpts if min_kpts > 0 else 0
				h_score = alpha_norm * d_score + beta_norm * lg_score

				if h_score > best_res['score']:
					best_res.update({'score': h_score, 'class': cls_name, 'lg': lg_score, 'inliers': inliers, 'dino_score': d_score})

		is_dino_good = any(s >= dino_high_conf_threshold for _, _, s in candidates)
		is_lg_good = (best_res['lg'] >= lg_norm_threshold and best_res['inliers'] >= lg_min_inliers)

		if best_res['score'] > 0 and (is_dino_good or is_lg_good):
			color = get_class_color(best_res['class'])

			overlay = annotated_img.copy()
			cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
			cv2.addWeighted(overlay, 0.3, annotated_img, 0.7, 0, annotated_img)

			cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)

			label = f"{best_res['class']}: {best_res['score']:.2f}"
			(text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

			cv2.rectangle(annotated_img, (x1, y1 - text_height - 10), (x1 + text_width + 10, y1), color, -1)
			cv2.putText(annotated_img, label, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

			all_matches.append({
				'detection_idx': i, 'box': [x1, y1, x2, y2],
				'matched_class': best_res['class'], 'hybrid_score': best_res['score'],
				'confidence': best_res['dino_score'],
				'lg_norm_score': best_res['lg'], 'lg_inliers': best_res['inliers']
			})
			logger.info(f"Det {i}: {best_res['class']} (Score: {best_res['score']:.2f})")
		else:
			overlay = annotated_img.copy()
			cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
			cv2.addWeighted(overlay, 0.5, annotated_img, 0.5, 0, annotated_img)

			cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (128, 128, 128), 2)

			center_x = (x1 + x2) // 2
			center_y = (y1 + y2) // 2
			cv2.putText(annotated_img, "?", (center_x - 15, center_y + 15),
					   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

			label = "Unknown"
			(text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
			cv2.rectangle(annotated_img, (x1, y1 - text_height - 10), (x1 + text_width + 10, y1), (128, 128, 128), -1)
			cv2.putText(annotated_img, label, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

			logger.info(f"Det {i}: Unknown (No confident match)")

	total_time = time.time() - start_time
	return img, annotated_img, all_matches, results, total_time, {}


def process_test_images(test_dir, output_dir, support_db, yolo_model, dinov3_processor, dinov3_model,
					   sp_session, lg_session, device, **kwargs):
	"""Wrapper to process a directory of images."""
	import glob
	from pathlib import Path

	test_images = []
	for ext in ['*.jpg', '*.png']:
		test_images.extend(glob.glob(str(Path(test_dir) / ext)))

	results = []
	for img_path in test_images:
		logger.info(f"\nProcessing: {Path(img_path).name}")
		_, annotated, matches, _, total_time, timing_info = detect_and_match_optimized(
			img_path, support_db, yolo_model, dinov3_processor, dinov3_model,
			sp_session, lg_session, device, **kwargs
		)
		if annotated is not None:
			Path(output_dir).mkdir(parents=True, exist_ok=True)
			cv2.imwrite(str(Path(output_dir) / Path(img_path).name), annotated)
			results.append({'image_name': Path(img_path).name, 'num_matches': len(matches)})
		else:
			logger.warning(f"Failed to process {Path(img_path).name}")
	return results


def main():
	args = parse_args()
	Path(args.output_dir).mkdir(parents=True, exist_ok=True)
	device_str = "cuda" if torch.cuda.is_available() else "cpu"

	models = load_model(args.yolo_path, device_str)
	yolo, d_proc, d_model, sp, lg, dev = models

	db_path = Path("Data/support_db.pt")
	try:
		if not db_path.exists():
			logger.error(f"Support DB not found at {db_path.absolute()}")
			logger.info("Please run build_gallery.py first!")
			return

		support_db = torch.load(str(db_path), map_location='cpu', weights_only=False)

		required_keys = ['gallery_matrix', 'sp_features', 'class_names']
		missing_keys = [k for k in required_keys if k not in support_db]
		if missing_keys:
			logger.error(f"Invalid support_db structure. Missing keys: {missing_keys}")
			logger.info("Please rebuild the gallery using build_gallery.py")
			return

		if support_db['gallery_matrix'] is None or len(support_db['sp_features']) == 0:
			logger.error("Support DB is empty")
			return

		logger.info(f"Support DB loaded: {len(support_db['class_names'])} images, {len(set(support_db['class_names']))} classes")
	except Exception as e:
		logger.error(f"Failed to load support DB: {e}")
		logger.info("Please run build_gallery.py first!")
		return

	process_test_images(
		Path(args.test_dir), Path(args.output_dir), support_db,
		yolo, d_proc, d_model, sp, lg, dev,
		conf_threshold=args.yolo_conf, top_k=args.top_k,
		dino_threshold=args.dino_thresh, lg_norm_threshold=args.lg_norm_thresh,
		lg_min_inliers=args.lg_min_inliers, batch_size=args.batch_size,
		alpha=args.alpha, beta=args.beta,
		dino_high_conf_threshold=args.dino_high_conf_threshold,
		skip_lg_inliers_value=args.skip_lg_inliers_value
	)


if __name__ == "__main__":
	main()

