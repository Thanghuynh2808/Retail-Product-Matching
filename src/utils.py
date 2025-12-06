import logging
import hashlib
import colorsys
import glob
import time
from pathlib import Path
from typing import List, Dict
import cv2
import torch
from ultralytics import YOLO
from transformers import AutoImageProcessor, AutoModel
import onnxruntime as ort

ort.set_default_logger_severity(3)


def setup_logging(level=logging.INFO):
	logging.basicConfig(
		level=level,
		format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
	)
	logger = logging.getLogger("retail_match")
	return logger


# Create module-level logger
logger = setup_logging()


def get_class_color(class_name: str):
	"""Generates a consistent BGR color for a given class name."""
	hash_value = int(hashlib.md5(class_name.encode('utf-8')).hexdigest(), 16)
	h = (hash_value % 100) / 100.0
	s = 0.8
	v = 0.9
	rgb = colorsys.hsv_to_rgb(h, s, v)
	return (int(rgb[2] * 255), int(rgb[1] * 255), int(rgb[0] * 255))


def load_support_images(support_dir: Path) -> List[Dict]:
	"""Loads support images from directories."""
	support_images = []
	for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
		for img_path in glob.glob(str(support_dir / '**' / ext), recursive=True):
			try:
				img = cv2.imread(img_path)
				if img is not None:
					class_name = Path(img_path).parent.name
					support_images.append({'image': img, 'class_name': class_name, 'path': img_path})
					logger.debug(f"Loaded: {class_name} - {Path(img_path).name}")
			except Exception as e:
				logger.warning(f"Error loading {img_path}: {e}")
	return support_images


def load_model(yolo_path, device_str):
	logger.info("Loading models...")
	start_time = time.time()
	device = torch.device(device_str)

	# 1. YOLO
	try:
		yolo_model = YOLO(str(yolo_path))
		logger.info("YOLO loaded successfully")
	except Exception as e:
		logger.error(f"Failed to load YOLO model from {yolo_path}: {e}")
		raise

	# 2. DINOv3
	try:
		dinov3_processor = AutoImageProcessor.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m")
		model = AutoModel.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m")
		dinov3_model = model.to(device)
		dinov3_model.eval()
		logger.info("DINOv3 loaded successfully")
	except Exception as e:
		logger.error(f"Failed to load DINOv3: {e}")
		raise

	# 3. ONNX Models (SuperPoint & LightGlue)
	providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if 'cuda' in device_str else ['CPUExecutionProvider']
	base_dir = Path(__file__).resolve().parent.parent
	sp_path = base_dir / "weights" / "lightglue" / "superpoint_batch.onnx"
	lg_path = base_dir / "weights" / "lightglue" / "lightglue_batch.onnx"

	try:
		if not sp_path.exists():
			raise FileNotFoundError(f"SuperPoint ONNX model not found at {sp_path}")
		if not lg_path.exists():
			raise FileNotFoundError(f"LightGlue ONNX model not found at {lg_path}")

		sp_session = ort.InferenceSession(str(sp_path), providers=providers)
		lg_session = ort.InferenceSession(str(lg_path), providers=providers)
		logger.info(f"ONNX Models loaded on {providers[0]}")
	except Exception as e:
		logger.error(f"Error loading ONNX models: {e}")
		raise

	logger.info(f"Total loading time: {time.time() - start_time:.2f}s")
	return yolo_model, dinov3_processor, dinov3_model, sp_session, lg_session, device

