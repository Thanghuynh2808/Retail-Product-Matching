"""
Benchmark script for LightGlueOptimized pipeline performance testing.
Collects comprehensive metrics and generates reports with tables and visualizations.
"""

import torch
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import glob
import time
import json
import logging
from typing import Dict, List, Tuple
import sys
import os

# Add parent directory to path to import modules
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


from src.utils import load_model
from src.core import detect_and_match_optimized
from main import parse_args

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Set style for plots
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except OSError:
    try:
        plt.style.use('seaborn-darkgrid')
    except OSError:
        plt.style.use('dark_background')
sns.set_palette("husl")


def collect_detailed_metrics(test_image_path: str, support_db: dict, yolo_model, 
                            dinov3_processor, dinov3_model, sp_session, lg_session, 
                            device, image_index: int = None, **kwargs) -> Dict:
    """
    Wrapper function to collect detailed metrics from pipeline execution.
    Returns comprehensive metrics dictionary.
    """
    metrics = {
        'image_name': Path(test_image_path).name,
        'image_path': str(test_image_path),
        'image_index': image_index,
        'output_filename': None,
        'total_time': 0,
        'io_load_time': 0,
        'io_save_time': 0,
        'preprocessing_time': 0,
        'yolo_time': 0,
        'dino_time': 0,
        'superpoint_time': 0,
        'matrix_matching_time': 0,
        'lightglue_time': 0,
        'overhead_time': 0,
        'num_detections': 0,
        'num_verifications': 0,
        'num_matches': 0,
        'num_skipped_lg': 0,
        'image_width': 0,
        'image_height': 0,
        'error': None
    }
    
    try:
        # Get image dimensions first
        img = cv2.imread(test_image_path)
        if img is None:
            metrics['error'] = 'Failed to load image'
            return metrics
        metrics['image_height'], metrics['image_width'] = img.shape[:2]
        
        # Remove output_dir from kwargs before passing to detect_and_match_optimized
        # (it doesn't accept this parameter)
        pipeline_kwargs = {k: v for k, v in kwargs.items() if k != 'output_dir'}
        
        # Run pipeline - now returns timing_info
        _, annotated_img, matches, results, total_time, timing_info = detect_and_match_optimized(
            test_image_path, support_db, yolo_model, dinov3_processor, dinov3_model,
            sp_session, lg_session, device, **pipeline_kwargs
        )
        
        # Extract timing info
        metrics['total_time'] = total_time
        metrics['yolo_time'] = timing_info.get('yolo', 0)
        metrics['dino_time'] = timing_info.get('dino', 0)
        metrics['superpoint_time'] = timing_info.get('superpoint', 0)
        metrics['matrix_matching_time'] = timing_info.get('matrix_matching', 0)
        metrics['lightglue_time'] = timing_info.get('lightglue', 0)
        metrics['preprocessing_time'] = timing_info.get('preprocessing', 0)
        metrics['io_load_time'] = timing_info.get('io_load', 0)
        
        # Extract counts
        metrics['num_detections'] = timing_info.get('num_detections', len(results.boxes) if results and results.boxes else 0)
        metrics['num_verifications'] = timing_info.get('total_verifications', 0)
        metrics['num_matches'] = timing_info.get('num_matches', len(matches))
        
        # Count skipped LG verifications
        num_skipped = 0
        for match in matches:
            if match.get('lg_inliers', 0) == kwargs.get('skip_lg_inliers_value', 999):
                num_skipped += 1
        metrics['num_skipped_lg'] = num_skipped
        
        # I/O: Save image with sequential number as filename
        if annotated_img is not None:
            io_save_start = time.time()
            
            # Draw number of detections on the image (top-left corner)
            num_detections = metrics.get('num_detections', 0)
            text = f"Detections: {num_detections}"
            
            # Get image dimensions for text positioning
            img_height, img_width = annotated_img.shape[:2]
            
            # Set text properties
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(0.6, min(img_width, img_height) / 800)  # Scale based on image size
            thickness = max(1, int(font_scale * 2))
            color = (0, 255, 0)  # Green color
            bg_color = (0, 0, 0)  # Black background
            
            # Get text size
            (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
            
            # Position: top-left corner with padding
            padding = 10
            x = padding
            y = text_height + padding + baseline
            
            # Draw background rectangle for better visibility
            cv2.rectangle(annotated_img, 
                         (x - 5, y - text_height - baseline - 5), 
                         (x + text_width + 5, y + 5), 
                         bg_color, -1)
            
            # Draw text
            cv2.putText(annotated_img, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)
            
            # Get original image extension
            original_ext = Path(test_image_path).suffix.lower()
            if not original_ext:
                original_ext = '.png'  # Default to .png if no extension
            
            # Use sequential number as filename (e.g., 1.png, 2.png, ...)
            if image_index is not None:
                output_filename = f"{image_index}{original_ext}"
            else:
                # Fallback to original name if index not provided
                output_filename = Path(test_image_path).name
            
            output_path = Path(kwargs.get('output_dir', '.')) / output_filename
            cv2.imwrite(str(output_path), annotated_img)
            metrics['output_filename'] = output_filename
            metrics['io_save_time'] = time.time() - io_save_start
        
        # Calculate overhead
        measured_time = (metrics['yolo_time'] + metrics['dino_time'] + 
                        metrics['superpoint_time'] + metrics['matrix_matching_time'] + 
                        metrics['lightglue_time'] + metrics['preprocessing_time'] + 
                        metrics['io_load_time'] + metrics['io_save_time'])
        metrics['overhead_time'] = max(0, metrics['total_time'] - measured_time)
        
    except Exception as e:
        metrics['error'] = str(e)
        logger.error(f"Error processing {test_image_path}: {e}")
    
    return metrics


def run_benchmark(test_dir: Path, output_dir: Path, support_db: dict, 
                  yolo_model, dinov3_processor, dinov3_model, 
                  sp_session, lg_session, device, **kwargs) -> pd.DataFrame:
    """
    Run benchmark on all test images and collect metrics.
    Returns DataFrame with all collected metrics.
    """
    test_images = []
    for ext in ['*.jpg', '*.jpeg', '*.png']:
        test_images.extend(glob.glob(str(test_dir / ext)))
    
    if not test_images:
        logger.warning(f"No test images found in {test_dir}")
        return pd.DataFrame()
    
    logger.info(f"Found {len(test_images)} test images")
    logger.info("Starting benchmark...")
    
    all_metrics = []
    start_time = time.time()
    
    for idx, img_path in enumerate(test_images, 1):
        logger.info(f"[{idx}/{len(test_images)}] Processing: {Path(img_path).name}")
        
        metrics = collect_detailed_metrics(
            img_path, support_db, yolo_model, dinov3_processor, dinov3_model,
            sp_session, lg_session, device, image_index=idx, output_dir=output_dir, **kwargs
        )
        
        # Log number of detections for this image
        if metrics.get('error') is None:
            logger.info(f"  -> Detected {metrics.get('num_detections', 0)} objects, saved as {metrics.get('output_filename', 'N/A')}")
        
        all_metrics.append(metrics)
        
        # Log progress
        if idx % 10 == 0:
            elapsed = time.time() - start_time
            avg_time = elapsed / idx
            remaining = (len(test_images) - idx) * avg_time
            logger.info(f"Progress: {idx}/{len(test_images)} | "
                       f"Elapsed: {elapsed:.1f}s | "
                       f"ETA: {remaining:.1f}s")
    
    total_elapsed = time.time() - start_time
    logger.info(f"Benchmark completed in {total_elapsed:.2f}s")
    
    df = pd.DataFrame(all_metrics)
    return df


def calculate_aggregate_metrics(df: pd.DataFrame) -> Dict:
    """Calculate aggregate statistics from metrics DataFrame."""
    if df.empty or 'total_time' not in df.columns:
        return {}
    
    # Filter out errors
    df_valid = df[df['error'].isna()].copy()
    
    if df_valid.empty:
        return {}
    
    metrics = {
        'total_images': len(df),
        'valid_images': len(df_valid),
        'failed_images': len(df) - len(df_valid),
        
        # Time statistics
        'total_processing_time': df_valid['total_time'].sum(),
        'avg_time_per_image': df_valid['total_time'].mean(),
        'median_time_per_image': df_valid['total_time'].median(),
        'min_time_per_image': df_valid['total_time'].min(),
        'max_time_per_image': df_valid['total_time'].max(),
        'std_time_per_image': df_valid['total_time'].std(),
        'p95_time_per_image': df_valid['total_time'].quantile(0.95),
        'p99_time_per_image': df_valid['total_time'].quantile(0.99),
        
        # Throughput
        'images_per_second': len(df_valid) / df_valid['total_time'].sum() if df_valid['total_time'].sum() > 0 else 0,
        
        # Detection statistics
        'total_detections': df_valid['num_detections'].sum(),
        'avg_detections_per_image': df_valid['num_detections'].mean(),
        'median_detections_per_image': df_valid['num_detections'].median(),
        'max_detections_per_image': df_valid['num_detections'].max(),
        'detections_per_second': df_valid['num_detections'].sum() / df_valid['total_time'].sum() if df_valid['total_time'].sum() > 0 else 0,
        
        # Verification statistics
        'total_verifications': df_valid['num_verifications'].sum(),
        'avg_verifications_per_image': df_valid['num_verifications'].mean(),
        'avg_verifications_per_detection': (df_valid['num_verifications'].sum() / 
                                           df_valid['num_detections'].sum() 
                                           if df_valid['num_detections'].sum() > 0 else 0),
        'verifications_per_second': df_valid['num_verifications'].sum() / df_valid['total_time'].sum() if df_valid['total_time'].sum() > 0 else 0,
        
        # Match statistics
        'total_matches': df_valid['num_matches'].sum(),
        'avg_matches_per_image': df_valid['num_matches'].mean(),
        'match_rate': (df_valid['num_matches'].sum() / 
                      df_valid['num_detections'].sum() 
                      if df_valid['num_detections'].sum() > 0 else 0),
        
        # Skip statistics
        'total_skipped_lg': df_valid['num_skipped_lg'].sum(),
        'skip_rate': (df_valid['num_skipped_lg'].sum() / 
                     df_valid['num_detections'].sum() 
                     if df_valid['num_detections'].sum() > 0 else 0),
        
        # Efficiency metrics
        'avg_time_per_detection': (df_valid['total_time'].sum() / 
                                   df_valid['num_detections'].sum() 
                                   if df_valid['num_detections'].sum() > 0 else 0),
        'avg_time_per_verification': (df_valid['lightglue_time'].sum() / 
                                      df_valid['num_verifications'].sum() 
                                      if df_valid['num_verifications'].sum() > 0 else 0),
    }
    
    # Stage-wise breakdown (if timing columns exist)
    timing_cols = ['yolo_time', 'dino_time', 'superpoint_time', 
                   'matrix_matching_time', 'lightglue_time', 
                   'preprocessing_time', 'io_load_time', 'io_save_time']
    
    for col in timing_cols:
        if col in df_valid.columns:
            metrics[f'avg_{col}'] = df_valid[col].mean()
            metrics[f'total_{col}'] = df_valid[col].sum()
            metrics[f'pct_{col}'] = (df_valid[col].sum() / 
                                     df_valid['total_time'].sum() * 100 
                                     if df_valid['total_time'].sum() > 0 else 0)
    
    # Calculate overhead
    if all(col in df_valid.columns for col in ['yolo_time', 'dino_time', 'superpoint_time', 
                                                'lightglue_time', 'preprocessing_time', 
                                                'io_load_time', 'io_save_time']):
        df_valid['calculated_overhead'] = (
            df_valid['total_time'] - 
            df_valid['yolo_time'] - 
            df_valid['dino_time'] - 
            df_valid['superpoint_time'] - 
            df_valid['lightglue_time'] - 
            df_valid['preprocessing_time'] - 
            df_valid['io_load_time'] - 
            df_valid['io_save_time']
        )
        metrics['avg_overhead_time'] = df_valid['calculated_overhead'].mean()
        metrics['pct_overhead'] = (df_valid['calculated_overhead'].sum() / 
                                  df_valid['total_time'].sum() * 100 
                                  if df_valid['total_time'].sum() > 0 else 0)
    
    return metrics


def create_summary_table(agg_metrics: Dict) -> pd.DataFrame:
    """Create summary statistics table."""
    if not agg_metrics:
        return pd.DataFrame()
    
    data = []
    
    # Overall statistics
    data.append(['Total Images Processed', agg_metrics.get('total_images', 0), ''])
    data.append(['Valid Images', agg_metrics.get('valid_images', 0), ''])
    data.append(['Failed Images', agg_metrics.get('failed_images', 0), ''])
    data.append(['', '', ''])
    
    # Time statistics
    data.append(['=== TIME STATISTICS ===', '', ''])
    data.append(['Total Processing Time', f"{agg_metrics.get('total_processing_time', 0):.2f}", 'seconds'])
    data.append(['Average Time per Image', f"{agg_metrics.get('avg_time_per_image', 0):.3f}", 'seconds'])
    data.append(['Median Time per Image', f"{agg_metrics.get('median_time_per_image', 0):.3f}", 'seconds'])
    data.append(['Min Time per Image', f"{agg_metrics.get('min_time_per_image', 0):.3f}", 'seconds'])
    data.append(['Max Time per Image', f"{agg_metrics.get('max_time_per_image', 0):.3f}", 'seconds'])
    data.append(['Std Dev Time', f"{agg_metrics.get('std_time_per_image', 0):.3f}", 'seconds'])
    data.append(['95th Percentile', f"{agg_metrics.get('p95_time_per_image', 0):.3f}", 'seconds'])
    data.append(['99th Percentile', f"{agg_metrics.get('p99_time_per_image', 0):.3f}", 'seconds'])
    data.append(['', '', ''])
    
    # Throughput
    data.append(['=== THROUGHPUT ===', '', ''])
    data.append(['Images per Second', f"{agg_metrics.get('images_per_second', 0):.2f}", 'IPS'])
    data.append(['Detections per Second', f"{agg_metrics.get('detections_per_second', 0):.2f}", 'DPS'])
    data.append(['Verifications per Second', f"{agg_metrics.get('verifications_per_second', 0):.2f}", 'VPS'])
    data.append(['', '', ''])
    
    # Detection statistics
    data.append(['=== DETECTION STATISTICS ===', '', ''])
    data.append(['Total Detections', int(agg_metrics.get('total_detections', 0)), ''])
    data.append(['Avg Detections per Image', f"{agg_metrics.get('avg_detections_per_image', 0):.2f}", ''])
    data.append(['Median Detections per Image', f"{agg_metrics.get('median_detections_per_image', 0):.2f}", ''])
    data.append(['Max Detections per Image', int(agg_metrics.get('max_detections_per_image', 0)), ''])
    data.append(['', '', ''])
    
    # Verification statistics
    data.append(['=== VERIFICATION STATISTICS ===', '', ''])
    data.append(['Total Verifications', int(agg_metrics.get('total_verifications', 0)), ''])
    data.append(['Avg Verifications per Image', f"{agg_metrics.get('avg_verifications_per_image', 0):.2f}", ''])
    data.append(['Avg Verifications per Detection', f"{agg_metrics.get('avg_verifications_per_detection', 0):.2f}", ''])
    data.append(['', '', ''])
    
    # Match statistics
    data.append(['=== MATCH STATISTICS ===', '', ''])
    data.append(['Total Matches', int(agg_metrics.get('total_matches', 0)), ''])
    data.append(['Avg Matches per Image', f"{agg_metrics.get('avg_matches_per_image', 0):.2f}", ''])
    data.append(['Match Rate', f"{agg_metrics.get('match_rate', 0)*100:.2f}", '%'])
    data.append(['', '', ''])
    
    # Skip statistics
    data.append(['=== SKIP STATISTICS ===', '', ''])
    data.append(['Total Skipped LightGlue', int(agg_metrics.get('total_skipped_lg', 0)), ''])
    data.append(['Skip Rate', f"{agg_metrics.get('skip_rate', 0)*100:.2f}", '%'])
    data.append(['', '', ''])
    
    # Efficiency metrics
    data.append(['=== EFFICIENCY METRICS ===', '', ''])
    data.append(['Avg Time per Detection', f"{agg_metrics.get('avg_time_per_detection', 0):.3f}", 'seconds'])
    data.append(['Avg Time per Verification', f"{agg_metrics.get('avg_time_per_verification', 0):.3f}", 'seconds'])
    
    df = pd.DataFrame(data, columns=['Metric', 'Value', 'Unit'])
    return df


def create_stage_breakdown_table(agg_metrics: Dict) -> pd.DataFrame:
    """Create stage-wise timing breakdown table."""
    stages = [
        ('YOLO Detection', 'yolo_time'),
        ('DINO Extraction', 'dino_time'),
        ('SuperPoint Extraction', 'superpoint_time'),
        ('Matrix Matching', 'matrix_matching_time'),
        ('LightGlue Verification', 'lightglue_time'),
        ('Preprocessing', 'preprocessing_time'),
        ('I/O Load', 'io_load_time'),
        ('I/O Save', 'io_save_time'),
        ('Overhead', 'overhead_time'),
    ]
    
    data = []
    for stage_name, key in stages:
        avg_key = f'avg_{key}'
        total_key = f'total_{key}'
        pct_key = f'pct_{key}'
        
        if avg_key in agg_metrics:
            data.append({
                'Stage': stage_name,
                'Avg Time (s)': f"{agg_metrics.get(avg_key, 0):.3f}",
                'Total Time (s)': f"{agg_metrics.get(total_key, 0):.2f}",
                'Percentage (%)': f"{agg_metrics.get(pct_key, 0):.2f}"
            })
    
    if not data:
        return pd.DataFrame()
    
    df = pd.DataFrame(data)
    return df


def create_visualizations(df: pd.DataFrame, agg_metrics: Dict, output_dir: Path):
    """Create visualization plots and save them."""
    if df.empty:
        logger.warning("No data to visualize")
        return
    
    df_valid = df[df['error'].isna()].copy()
    if df_valid.empty:
        logger.warning("No valid data to visualize")
        return
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Time distribution histogram
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Pipeline Performance Analysis', fontsize=16, fontweight='bold')
    
    # Time per image distribution
    axes[0, 0].hist(df_valid['total_time'], bins=30, edgecolor='black', alpha=0.7)
    axes[0, 0].axvline(df_valid['total_time'].mean(), color='red', linestyle='--', 
                       label=f'Mean: {df_valid["total_time"].mean():.3f}s')
    axes[0, 0].axvline(df_valid['total_time'].median(), color='green', linestyle='--', 
                       label=f'Median: {df_valid["total_time"].median():.3f}s')
    axes[0, 0].set_xlabel('Time per Image (seconds)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Time Distribution per Image')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Detections per image
    axes[0, 1].hist(df_valid['num_detections'], bins=20, edgecolor='black', alpha=0.7, color='orange')
    axes[0, 1].axvline(df_valid['num_detections'].mean(), color='red', linestyle='--', 
                       label=f'Mean: {df_valid["num_detections"].mean():.2f}')
    axes[0, 1].set_xlabel('Number of Detections')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Detections per Image Distribution')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Time vs Detections scatter
    axes[1, 0].scatter(df_valid['num_detections'], df_valid['total_time'], 
                      alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    axes[1, 0].set_xlabel('Number of Detections')
    axes[1, 0].set_ylabel('Total Time (seconds)')
    axes[1, 0].set_title('Time vs Number of Detections')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Time vs Verifications scatter
    if 'num_verifications' in df_valid.columns:
        axes[1, 1].scatter(df_valid['num_verifications'], df_valid['total_time'], 
                          alpha=0.6, s=50, edgecolors='black', linewidth=0.5, color='green')
        axes[1, 1].set_xlabel('Number of Verifications')
        axes[1, 1].set_ylabel('Total Time (seconds)')
        axes[1, 1].set_title('Time vs Number of Verifications')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'performance_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Stage-wise breakdown pie chart
    timing_cols = ['yolo_time', 'dino_time', 'superpoint_time', 
                   'lightglue_time', 'preprocessing_time', 'io_load_time', 'io_save_time']
    stage_names = ['YOLO', 'DINO', 'SuperPoint', 'LightGlue', 'Preprocessing', 'I/O Load', 'I/O Save']
    
    stage_times = []
    valid_stages = []
    for col, name in zip(timing_cols, stage_names):
        if col in df_valid.columns:
            total = df_valid[col].sum()
            if total > 0:
                stage_times.append(total)
                valid_stages.append(name)
    
    if stage_times:
        fig, ax = plt.subplots(figsize=(10, 8))
        colors = plt.cm.Set3(np.linspace(0, 1, len(stage_times)))
        wedges, texts, autotexts = ax.pie(stage_times, labels=valid_stages, autopct='%1.1f%%',
                                          colors=colors, startangle=90, textprops={'fontsize': 10})
        
        for autotext in autotexts:
            autotext.set_color('black')
            autotext.set_fontweight('bold')
        
        ax.set_title('Stage-wise Time Breakdown', fontsize=14, fontweight='bold', pad=20)
        plt.savefig(output_dir / 'stage_breakdown_pie.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 3. Stage-wise bar chart
    if stage_times:
        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.bar(valid_stages, stage_times, color=colors, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('Total Time (seconds)', fontsize=12)
        ax.set_xlabel('Stage', fontsize=12)
        ax.set_title('Total Time per Stage', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}s',
                   ha='center', va='bottom', fontsize=9)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(output_dir / 'stage_breakdown_bar.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 4. Throughput over time (if processing order matters)
    fig, ax = plt.subplots(figsize=(12, 6))
    df_valid_sorted = df_valid.sort_values('total_time').reset_index(drop=True)
    df_valid_sorted = df_valid_sorted.copy()
    df_valid_sorted['cumulative_images'] = range(1, len(df_valid_sorted) + 1)
    df_valid_sorted['cumulative_time'] = df_valid_sorted['total_time'].cumsum()
    df_valid_sorted['throughput'] = df_valid_sorted['cumulative_images'] / df_valid_sorted['cumulative_time']
    
    ax.plot(df_valid_sorted['cumulative_images'], df_valid_sorted['throughput'], 
           linewidth=2, marker='o', markersize=3)
    avg_ips = agg_metrics.get('images_per_second', 0)
    if avg_ips > 0:
        ax.axhline(y=avg_ips, color='r', 
                  linestyle='--', label=f'Average: {avg_ips:.2f} IPS')
    ax.set_xlabel('Number of Images Processed', fontsize=12)
    ax.set_ylabel('Throughput (Images/Second)', fontsize=12)
    ax.set_title('Throughput Over Time', fontsize=14, fontweight='bold')
    if avg_ips > 0:
        ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'throughput_over_time.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Visualizations saved to {output_dir}")


def convert_to_native_types(obj):
    """Convert numpy/pandas types to Python native types for JSON serialization."""
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_native_types(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_native_types(item) for item in obj]
    elif pd.isna(obj):
        return None
    else:
        return obj


def generate_report(df: pd.DataFrame, agg_metrics: Dict, output_dir: Path):
    """Generate comprehensive benchmark report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Save raw data
    df.to_csv(output_dir / 'raw_metrics.csv', index=False)
    logger.info(f"Raw metrics saved to {output_dir / 'raw_metrics.csv'}")
    
    # 2. Save aggregate metrics as JSON (convert numpy/pandas types first)
    agg_metrics_serializable = convert_to_native_types(agg_metrics)
    with open(output_dir / 'aggregate_metrics.json', 'w') as f:
        json.dump(agg_metrics_serializable, f, indent=2)
    logger.info(f"Aggregate metrics saved to {output_dir / 'aggregate_metrics.json'}")
    
    # 3. Create and save summary table
    summary_table = create_summary_table(agg_metrics)
    summary_table.to_csv(output_dir / 'summary_statistics.csv', index=False)
    try:
        summary_table.to_excel(output_dir / 'summary_statistics.xlsx', index=False)
    except ImportError:
        logger.warning("openpyxl not installed, skipping Excel export")
    logger.info(f"Summary statistics saved to {output_dir / 'summary_statistics.csv'}")
    
    # 4. Create and save stage breakdown table
    stage_table = create_stage_breakdown_table(agg_metrics)
    if not stage_table.empty:
        stage_table.to_csv(output_dir / 'stage_breakdown.csv', index=False)
        try:
            stage_table.to_excel(output_dir / 'stage_breakdown.xlsx', index=False)
        except ImportError:
            logger.warning("openpyxl not installed, skipping Excel export")
        logger.info(f"Stage breakdown saved to {output_dir / 'stage_breakdown.csv'}")
    
    # 5. Create visualizations
    create_visualizations(df, agg_metrics, output_dir)
    
    # 6. Print summary to console
    print("\n" + "="*80)
    print("BENCHMARK SUMMARY REPORT")
    print("="*80)
    print("\n" + summary_table.to_string(index=False))
    print("\n" + "="*80)
    if not stage_table.empty:
        print("\nSTAGE-WISE BREAKDOWN")
        print("="*80)
        print("\n" + stage_table.to_string(index=False))
    print("\n" + "="*80)
    print(f"\nAll reports saved to: {output_dir.absolute()}")
    print("="*80 + "\n")


def main():
    """Main benchmark function."""
    args = parse_args()
    
    # Setup paths
    test_dir = Path(args.test_dir)
    output_dir = Path(args.output_dir) / 'top_k3_512'
    report_dir = output_dir / 'benchmark_report'    
    report_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup device
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device_str}")
    
    # Load models
    logger.info("Loading models...")
    models = load_model(args.yolo_path, device_str)
    yolo, d_proc, d_model, sp, lg, dev = models
    
    # Load support DB
    db_path = Path("../data/support_db.pt")
    if not db_path.exists():
        logger.error(f"Support DB not found at {db_path.absolute()}")
        logger.info("Please run build_gallery.py first!")
        return
    
    support_db = torch.load(str(db_path), map_location='cpu', weights_only=False)
    logger.info(f"Support DB loaded: {len(support_db['class_names'])} images, "
               f"{len(set(support_db['class_names']))} classes")
    
    # Prepare kwargs (output_dir will be added in run_benchmark)
    kwargs = {
        'conf_threshold': args.yolo_conf,
        'top_k': args.top_k,
        'iou_threshold': 0.45,  # Default YOLO IOU
        'dino_threshold': args.dino_thresh,
        'lg_norm_threshold': args.lg_norm_thresh,
        'lg_min_inliers': args.lg_min_inliers,
        'batch_size': args.batch_size,
        'alpha': args.alpha,
        'beta': args.beta,
        'dino_high_conf_threshold': args.dino_high_conf_threshold,
        'skip_lg_inliers_value': args.skip_lg_inliers_value
    }
    
    # Run benchmark
    logger.info("Starting benchmark...")
    df = run_benchmark(
        test_dir, output_dir, support_db,
        yolo, d_proc, d_model, sp, lg, dev, **kwargs
    )
    
    if df.empty:
        logger.error("No data collected from benchmark")
        return
    
    # Calculate aggregate metrics
    logger.info("Calculating aggregate metrics...")
    agg_metrics = calculate_aggregate_metrics(df)
    
    # Generate report
    logger.info("Generating report...")
    generate_report(df, agg_metrics, report_dir)
    
    logger.info("Benchmark completed successfully!")


if __name__ == "__main__":
    main()

