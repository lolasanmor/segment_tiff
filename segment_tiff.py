#!/usr/bin/env python3
"""
Geospatial SAM Segmentation Tool

Automated object segmentation on georeferenced TIFF imagery using Meta's
Segment Anything Model (SAM). Extracts building footprints and other features
as georeferenced GeoJSON polygons.

"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt
import rasterio
from rasterio.features import shapes
import geopandas as gpd
from shapely.geometry import shape
import torch
import tifffile

try:
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
except ImportError:
    print("ERROR: segment_anything not found. Install with:")
    print("  pip install git+https://github.com/facebookresearch/segment-anything.git")
    sys.exit(1)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


class GeospatialSAM:
    """
    Main class for geospatial segmentation using SAM.
    
    Handles TIFF cropping, SAM inference, and GeoJSON export with
    proper georeferencing.
    """
    
    # Available SAM model checkpoints
    SAM_CHECKPOINTS = {
        'vit_h': 'https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth',
        'vit_l': 'https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth',
        'vit_b': 'https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth'
    }
    
    def __init__(
        self,
        model_type: str = 'vit_h',
        checkpoint_path: Optional[str] = None,
        device: str = 'auto',
        min_area: int = 200
    ):
        """
        Initialize the GeospatialSAM processor.
        
        Args:
            model_type: SAM model variant ('vit_h', 'vit_l', 'vit_b')
            checkpoint_path: Path to SAM checkpoint file
            device: Device for inference ('cuda', 'cpu', or 'auto')
            min_area: Minimum polygon area in pixels to filter noise
        """
        self.model_type = model_type
        self.min_area = min_area
        
        # Auto-detect device
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        logger.info(f"Using device: {self.device}")
        
        # Load SAM model
        self.sam = self._load_sam_model(checkpoint_path)
        self.mask_generator = SamAutomaticMaskGenerator(self.sam)
        
    def _load_sam_model(self, checkpoint_path: Optional[str]):
        """
        Load SAM model from checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file or None for auto-download
            
        Returns:
            Loaded SAM model
        """
        if checkpoint_path is None:
            checkpoint_path = self._download_checkpoint()
        
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}\n"
                f"Download it from: {self.SAM_CHECKPOINTS[self.model_type]}"
            )
        
        logger.info(f"Loading SAM model '{self.model_type}' from {checkpoint_path}")
        
        try:
            sam = sam_model_registry[self.model_type](checkpoint=checkpoint_path)
            sam.to(device=self.device)
            logger.info("SAM model loaded successfully")
            return sam
        except Exception as e:
            logger.error(f"Failed to load SAM model: {e}")
            raise
    
    def _download_checkpoint(self) -> str:
        """
        Download SAM checkpoint if not present.
        
        Returns:
            Path to downloaded checkpoint
        """
        checkpoint_dir = Path('checkpoints')
        checkpoint_dir.mkdir(exist_ok=True)
        
        checkpoint_filename = f"sam_{self.model_type}.pth"
        checkpoint_path = checkpoint_dir / checkpoint_filename
        
        if checkpoint_path.exists():
            logger.info(f"Found existing checkpoint: {checkpoint_path}")
            return str(checkpoint_path)
        
        logger.info(f"Downloading checkpoint for {self.model_type}...")
        
        try:
            import urllib.request
            url = self.SAM_CHECKPOINTS[self.model_type]
            
            def progress_hook(count, block_size, total_size):
                percent = int(count * block_size * 100 / total_size)
                sys.stdout.write(f"\rDownloading: {percent}%")
                sys.stdout.flush()
            
            urllib.request.urlretrieve(url, checkpoint_path, progress_hook)
            print()  # New line after progress
            logger.info(f"Checkpoint downloaded to {checkpoint_path}")
            return str(checkpoint_path)
            
        except Exception as e:
            logger.error(f"Failed to download checkpoint: {e}")
            logger.info(f"Please download manually from: {self.SAM_CHECKPOINTS[self.model_type]}")
            raise
    
    def crop_tiff(
        self,
        input_path: str,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        output_path: Optional[str] = None
    ) -> Tuple[np.ndarray, object, object]:
        """
        Crop a TIFF image while preserving geospatial metadata.
        
        Args:
            input_path: Path to input TIFF file
            bbox: Bounding box as (x_start, y_start, width, height)
            output_path: Optional path to save cropped TIFF
            
        Returns:
            Tuple of (cropped_image, transform, crs)
        """
        logger.info(f"Opening TIFF: {input_path}")
        
        try:
            with rasterio.open(input_path) as src:
                # Read full image or crop if bbox specified
                if bbox is None:
                    logger.info("No bbox specified, using full image")
                    img = src.read([1, 2, 3])
                    img = np.moveaxis(img, 0, -1)
                    transform = src.transform
                else:
                    x_start, y_start, width, height = bbox
                    x_end = x_start + width
                    y_end = y_start + height
                    
                    logger.info(f"Cropping bbox: x={x_start}-{x_end}, y={y_start}-{y_end}")
                    
                    # Read using tifffile for efficient cropping
                    with tifffile.TiffFile(input_path) as tif:
                        data = tif.series[0].asarray()
                    
                    img = data[y_start:y_end, x_start:x_end, :]
                    
                    # Calculate new transform for cropped region
                    transform = src.transform * rasterio.Affine.translation(x_start, y_start)
                
                crs = src.crs
                
                if 0 in img.shape:
                    raise ValueError(f"Invalid crop dimensions: {img.shape}")
                
                logger.info(f"Cropped image shape: {img.shape}")
                
                # Save cropped TIFF if requested
                if output_path:
                    logger.info(f"Saving cropped TIFF to {output_path}")
                    tifffile.imwrite(output_path, img, compression='deflate')
                
                return img, transform, crs
                
        except Exception as e:
            logger.error(f"Failed to crop TIFF: {e}")
            raise
    
    def segment_image(self, image: np.ndarray) -> List[dict]:
        """
        Run SAM segmentation on an image.
        
        Args:
            image: Input image as numpy array (H, W, C)
            
        Returns:
            List of mask dictionaries from SAM
        """
        logger.info("Running SAM segmentation...")
        
        # Ensure image is uint8
        if image.dtype != np.uint8:
            if image.max() > 255:
                image = (image / image.max() * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)
        
        try:
            masks = self.mask_generator.generate(image)
            logger.info(f"Generated {len(masks)} masks")
            return masks
            
        except Exception as e:
            logger.error(f"Segmentation failed: {e}")
            raise
    
    def masks_to_geojson(
        self,
        masks: List[dict],
        transform: object,
        crs: object,
        output_path: str
    ):
        """
        Convert SAM masks to georeferenced GeoJSON polygons.
        
        Args:
            masks: List of mask dictionaries from SAM
            transform: Rasterio affine transform
            crs: Coordinate reference system
            output_path: Path to save GeoJSON file
        """
        logger.info("Converting masks to georeferenced polygons...")
        
        polygons = []
        filtered_count = 0
        
        for mask_dict in masks:
            area = mask_dict.get('area', 0)
            
            # Filter by minimum area
            if area < self.min_area:
                filtered_count += 1
                continue
            
            mask = mask_dict['segmentation'].astype(np.uint8)
            
            # Convert mask to polygon geometries
            for geom, val in shapes(mask, mask=mask, transform=transform):
                if val == 1:  # Only include mask pixels
                    polygons.append(shape(geom))
        
        logger.info(f"Created {len(polygons)} polygons (filtered {filtered_count} small objects)")
        
        if not polygons:
            logger.warning("No polygons generated. Try reducing --min-area parameter.")
            return
        
        # Create GeoDataFrame and save
        try:
            gdf = gpd.GeoDataFrame(geometry=polygons, crs=crs)
            gdf['area_pixels'] = gdf.geometry.area
            
            # Create output directory if needed
            output_dir = os.path.dirname(output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            
            gdf.to_file(output_path, driver='GeoJSON')
            logger.info(f"GeoJSON saved: {output_path}")
            
        except Exception as e:
            logger.error(f"Failed to save GeoJSON: {e}")
            raise
    
    def visualize_results(
        self,
        image: np.ndarray,
        masks: List[dict],
        output_path: Optional[str] = None
    ):
        """
        Visualize segmentation results.
        
        Args:
            image: Original image
            masks: List of SAM masks
            output_path: Optional path to save visualization
        """
        logger.info("Generating visualization...")
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        
        # Original image
        axes[0].imshow(image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Segmentation overlay
        axes[1].imshow(image)
        
        # Sort masks by area for better visualization
        sorted_masks = sorted(masks, key=lambda x: x.get('area', 0), reverse=True)
        
        # Overlay masks with transparency
        for mask_dict in sorted_masks[:100]:  # Limit to top 100 for visibility
            mask = mask_dict['segmentation']
            color = np.random.random(3)
            axes[1].imshow(
                np.dstack([mask * c for c in color] + [mask * 0.5]),
                alpha=0.6
            )
        
        axes[1].set_title(f'Segmentation ({len(masks)} objects)')
        axes[1].axis('off')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Visualization saved: {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    def process(
        self,
        input_tiff: str,
        output_geojson: str,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        save_crop: bool = False,
        visualize: bool = False
    ):
        """
        Complete processing pipeline.
        
        Args:
            input_tiff: Path to input TIFF file
            output_geojson: Path to output GeoJSON file
            bbox: Optional bounding box for cropping
            save_crop: Whether to save cropped TIFF
            visualize: Whether to display visualization
        """
        logger.info("=" * 60)
        logger.info("GEOSPATIAL SAM SEGMENTATION")
        logger.info("=" * 60)
        
        # Step 1: Crop TIFF
        crop_path = None
        if save_crop:
            crop_path = output_geojson.replace('.geojson', '_crop.tif')
        
        image, transform, crs = self.crop_tiff(
            input_tiff,
            bbox=bbox,
            output_path=crop_path
        )
        
        # Step 2: Run SAM segmentation
        masks = self.segment_image(image)
        
        # Step 3: Convert to GeoJSON
        self.masks_to_geojson(masks, transform, crs, output_geojson)
        
        # Step 4: Visualize (optional)
        if visualize:
            viz_path = output_geojson.replace('.geojson', '_visualization.png')
            self.visualize_results(image, masks, output_path=viz_path)
        
        logger.info("=" * 60)
        logger.info("PROCESSING COMPLETE")
        logger.info("=" * 60)


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Geospatial SAM Segmentation Tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process entire TIFF
  python segment_tiff.py --input data/ortho.tif --output results/segments.geojson
  
  # Process specific region
  python segment_tiff.py --input data/ortho.tif --bbox 10800 14467 2000 2000
  
  # With visualization and GPU
  python segment_tiff.py --input data/ortho.tif --device cuda --visualize
        """
    )
    
    # Required arguments
    parser.add_argument(
        '--input', '-i',
        type=str,
        required=True,
        help='Path to input TIFF file'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='output.geojson',
        help='Path to output GeoJSON file (default: output.geojson)'
    )
    
    # Optional arguments
    parser.add_argument(
        '--bbox', '-b',
        type=int,
        nargs=4,
        metavar=('X', 'Y', 'WIDTH', 'HEIGHT'),
        help='Bounding box for cropping: x_start y_start width height'
    )
    
    parser.add_argument(
        '--min-area',
        type=int,
        default=200,
        help='Minimum polygon area in pixels (default: 200)'
    )
    
    parser.add_argument(
        '--checkpoint',
        type=str,
        help='Path to SAM checkpoint file (auto-downloads if not specified)'
    )
    
    parser.add_argument(
        '--model-type',
        type=str,
        choices=['vit_h', 'vit_l', 'vit_b'],
        default='vit_h',
        help='SAM model variant (default: vit_h)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        choices=['auto', 'cuda', 'cpu'],
        default='auto',
        help='Device for inference (default: auto)'
    )
    
    parser.add_argument(
        '--save-crop',
        action='store_true',
        help='Save cropped TIFF to disk'
    )
    
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Generate and save visualization'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_arguments()
    
    # Set logging level
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    
    # Validate input file
    if not os.path.exists(args.input):
        logger.error(f"Input file not found: {args.input}")
        sys.exit(1)
    
    # Convert bbox to tuple if provided
    bbox = tuple(args.bbox) if args.bbox else None
    
    try:
        # Initialize processor
        processor = GeospatialSAM(
            model_type=args.model_type,
            checkpoint_path=args.checkpoint,
            device=args.device,
            min_area=args.min_area
        )
        
        # Run processing pipeline
        processor.process(
            input_tiff=args.input,
            output_geojson=args.output,
            bbox=bbox,
            save_crop=args.save_crop,
            visualize=args.visualize
        )
        
        logger.info("✓ Success!")
        
    except KeyboardInterrupt:
        logger.warning("Process interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Processing failed: {e}", exc_info=args.verbose)
        sys.exit(1)


if __name__ == '__main__':
    main()
