import argparse
from pathlib import Path
import cv2
import torch
import glob

from src.utils import load_model, logger
from src.core import detect_and_match_optimized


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


def process_test_images(test_dir, output_dir, support_db, yolo_model, dinov3_processor, dinov3_model,
					   sp_session, lg_session, device, **kwargs):
	"""Wrapper to process a directory of images."""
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

