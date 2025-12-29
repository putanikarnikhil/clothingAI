#!/usr/bin/env python3
"""
Visual ChangeNet Dataset Preparation Tool
A Gradio-based tool for preparing datasets for NVIDIA Visual ChangeNet training.
Matches test images to reference designs and generates binary masks from COCO annotations.
Usage:
    python changenet_dataset_tool.py \
        --coco-json /path/to/_annotations.coco.json \
        --reference-folder /path/to/reference_images \
        --good-folder /path/to/good_images \
        --output-folder /path/to/output
Requirements:
    pip install gradio opencv-python numpy pillow scikit-image
"""
import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import gradio as gr
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim
# ============================================================================
# COCO Mask Generator
# ============================================================================
class COCOMaskGenerator:
    """Generates binary masks from COCO format annotations."""
    
    def __init__(self, coco_json_path: str):
        self.coco_json_path = Path(coco_json_path)
        self.images_dir = self.coco_json_path.parent
        
        with open(coco_json_path, 'r') as f:
            self.coco_data = json.load(f)
        
        # Build lookup dictionaries
        self.image_id_to_info = {img['id']: img for img in self.coco_data['images']}
        self.filename_to_image_id = {img['file_name']: img['id'] for img in self.coco_data['images']}
        
        # Group annotations by image_id
        self.image_annotations: Dict[int, List] = {}
        for ann in self.coco_data.get('annotations', []):
            img_id = ann['image_id']
            if img_id not in self.image_annotations:
                self.image_annotations[img_id] = []
            self.image_annotations[img_id].append(ann)
        
        # Cache for generated masks
        self._mask_cache: Dict[str, np.ndarray] = {}
    
    def get_defective_images(self) -> List[str]:
        """Return list of defective image filenames."""
        return [img['file_name'] for img in self.coco_data['images']]
    
    def get_image_path(self, filename: str) -> Path:
        """Get full path to an image file."""
        return self.images_dir / filename
    
    def generate_mask(self, filename: str) -> np.ndarray:
        """Generate binary mask for an image. Returns 0 for background, 255 for defect."""
        if filename in self._mask_cache:
            return self._mask_cache[filename]
        
        if filename not in self.filename_to_image_id:
            raise ValueError(f"Image {filename} not found in COCO annotations")
        
        image_id = self.filename_to_image_id[filename]
        image_info = self.image_id_to_info[image_id]
        height, width = image_info['height'], image_info['width']
        
        # Create empty mask
        mask = np.zeros((height, width), dtype=np.uint8)
        
        # Draw all annotations for this image
        annotations = self.image_annotations.get(image_id, [])
        for ann in annotations:
            if 'segmentation' in ann and ann['segmentation']:
                for seg in ann['segmentation']:
                    if isinstance(seg, list) and len(seg) >= 6:
                        # Convert flat list to polygon points
                        pts = np.array(seg).reshape(-1, 2).astype(np.int32)
                        cv2.fillPoly(mask, [pts], 255)
        
        self._mask_cache[filename] = mask
        return mask
# ============================================================================
# Auto-Matching Engine
# ============================================================================
class ImageMatcher:
    """Matches test images to reference images using feature similarity."""
    
    def __init__(self, reference_folder: str):
        self.reference_folder = Path(reference_folder)
        self.reference_images: List[str] = []
        self.reference_features: Dict[str, np.ndarray] = {}
        self.reference_thumbnails: Dict[str, np.ndarray] = {}
        
        self._load_references()
    
    def _load_references(self):
        """Load and precompute features for all reference images."""
        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        
        for f in sorted(self.reference_folder.iterdir()):
            if f.suffix.lower() in extensions:
                self.reference_images.append(f.name)
                
                # Load image
                img = cv2.imread(str(f))
                if img is not None:
                    # Store thumbnail for display
                    thumb = cv2.resize(img, (150, 150))
                    self.reference_thumbnails[f.name] = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)
                    
                    # Compute features (resized grayscale for SSIM)
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    resized = cv2.resize(gray, (256, 256))
                    self.reference_features[f.name] = resized
    
    def get_reference_image_path(self, filename: str) -> Path:
        """Get full path to a reference image."""
        return self.reference_folder / filename
    
    def match(self, test_image_path: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Find best matching reference images for a test image.
        Returns list of (filename, confidence) tuples, sorted by confidence descending.
        """
        # Load test image
        img = cv2.imread(str(test_image_path))
        if img is None:
            return []
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        test_resized = cv2.resize(gray, (256, 256))
        
        # Compute similarity with all references
        scores = []
        for ref_name, ref_features in self.reference_features.items():
            try:
                score = ssim(test_resized, ref_features)
                scores.append((ref_name, score))
            except Exception:
                scores.append((ref_name, 0.0))
        
        # Sort by score descending and return top_k
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
# ============================================================================
# Dataset Output Manager
# ============================================================================
class DatasetManager:
    """Manages the output dataset structure and progress persistence."""
    
    def __init__(self, output_folder: str):
        self.output_folder = Path(output_folder)
        self.a_dir = self.output_folder / 'A'
        self.b_dir = self.output_folder / 'B'
        self.label_dir = self.output_folder / 'label'
        self.list_dir = self.output_folder / 'list'
        self.progress_file = self.output_folder / 'progress.json'
        
        # Create directories
        for d in [self.a_dir, self.b_dir, self.label_dir, self.list_dir]:
            d.mkdir(parents=True, exist_ok=True)
        
        # Initialize list files if they don't exist
        for split in ['train.txt', 'test.txt', 'val.txt']:
            split_file = self.list_dir / split
            if not split_file.exists():
                split_file.touch()
        
        # Load or initialize progress
        self.progress = self._load_progress()
    
    def _load_progress(self) -> dict:
        """Load progress from file or return default."""
        if self.progress_file.exists():
            with open(self.progress_file, 'r') as f:
                return json.load(f)
        return {
            'processed': [],
            'skipped': [],
            'current_index': 0,
            'next_image_number': 1,
            'mappings': {}
        }
    
    def save_progress(self):
        """Save progress to file."""
        with open(self.progress_file, 'w') as f:
            json.dump(self.progress, f, indent=2)
    
    def get_next_image_name(self) -> str:
        """Get the next sequential image name."""
        num = self.progress['next_image_number']
        return f"image_{num:04d}.jpg"
    
    def determine_split(self) -> str:
        """Randomly determine train/test/val split (70/20/10)."""
        r = random.random()
        if r < 0.7:
            return 'train'
        elif r < 0.9:
            return 'test'
        else:
            return 'val'
    
    def save_entry(self, test_image_path: str, reference_image_path: str, 
                   mask: np.ndarray, original_filename: str) -> Tuple[str, str]:
        """
        Save a dataset entry.
        Returns (output_filename, split).
        """
        output_name = self.get_next_image_name()
        split = self.determine_split()
        
        # Copy test image to A/
        test_img = Image.open(test_image_path)
        test_img.save(self.a_dir / output_name)
        
        # Copy reference image to B/
        ref_img = Image.open(reference_image_path)
        # Resize reference to match test image size
        ref_img_resized = ref_img.resize(test_img.size, Image.Resampling.LANCZOS)
        ref_img_resized.save(self.b_dir / output_name)
        
        # Save mask to label/
        mask_img = Image.fromarray(mask)
        mask_img = mask_img.resize(test_img.size, Image.Resampling.NEAREST)
        mask_img.save(self.label_dir / output_name)
        
        # Append to split file
        with open(self.list_dir / f'{split}.txt', 'a') as f:
            f.write(output_name + '\n')
        
        # Update progress
        self.progress['processed'].append(original_filename)
        self.progress['next_image_number'] += 1
        self.progress['mappings'][original_filename] = {
            'reference': Path(reference_image_path).name,
            'output': output_name,
            'split': split
        }
        self.save_progress()
        
        return output_name, split
    
    def skip_entry(self, original_filename: str):
        """Mark an entry as skipped."""
        if original_filename not in self.progress['skipped']:
            self.progress['skipped'].append(original_filename)
        self.save_progress()
    
    def undo_last(self) -> Optional[str]:
        """Undo the last saved entry. Returns the original filename or None."""
        if not self.progress['processed']:
            return None
        
        last_file = self.progress['processed'].pop()
        mapping = self.progress['mappings'].pop(last_file, None)
        
        if mapping:
            output_name = mapping['output']
            split = mapping['split']
            
            # Remove files
            for d in [self.a_dir, self.b_dir, self.label_dir]:
                f = d / output_name
                if f.exists():
                    f.unlink()
            
            # Remove from split file
            split_file = self.list_dir / f'{split}.txt'
            if split_file.exists():
                lines = split_file.read_text().strip().split('\n')
                lines = [l for l in lines if l != output_name]
                split_file.write_text('\n'.join(lines) + '\n' if lines else '')
            
            self.progress['next_image_number'] = max(1, self.progress['next_image_number'] - 1)
        
        self.save_progress()
        return last_file
    
    def is_processed(self, filename: str) -> bool:
        """Check if a file has been processed."""
        return filename in self.progress['processed']
    
    def is_skipped(self, filename: str) -> bool:
        """Check if a file has been skipped."""
        return filename in self.progress['skipped']
    
    def get_stats(self) -> dict:
        """Get current statistics."""
        train_count = len((self.list_dir / 'train.txt').read_text().strip().split('\n')) if (self.list_dir / 'train.txt').read_text().strip() else 0
        test_count = len((self.list_dir / 'test.txt').read_text().strip().split('\n')) if (self.list_dir / 'test.txt').read_text().strip() else 0
        val_count = len((self.list_dir / 'val.txt').read_text().strip().split('\n')) if (self.list_dir / 'val.txt').read_text().strip() else 0
        
        return {
            'processed': len(self.progress['processed']),
            'skipped': len(self.progress['skipped']),
            'train': train_count,
            'test': test_count,
            'val': val_count
        }
# ============================================================================
# Gradio Web Interface
# ============================================================================
class DatasetToolUI:
    """Gradio-based user interface for the dataset tool."""
    
    def __init__(self, coco_json_path: str, reference_folder: str, 
                 good_folder: str, output_folder: str):
        # Initialize components
        self.mask_generator = COCOMaskGenerator(coco_json_path)
        self.matcher = ImageMatcher(reference_folder)
        self.dataset_manager = DatasetManager(output_folder)
        self.good_folder = Path(good_folder)
        
        # Build list of all test images (defective + good)
        self.all_test_images: List[Tuple[str, str, bool]] = []  # (filename, full_path, is_defective)
        
        # Add defective images
        for fname in self.mask_generator.get_defective_images():
            full_path = str(self.mask_generator.get_image_path(fname))
            self.all_test_images.append((fname, full_path, True))
        
        # Add good images
        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        for f in sorted(self.good_folder.iterdir()):
            if f.suffix.lower() in extensions:
                self.all_test_images.append((f.name, str(f), False))
        
        # Shuffle for random order
        random.shuffle(self.all_test_images)
        
        # Current state
        self.current_index = self._find_next_unprocessed(0)
        self.selected_reference: Optional[str] = None
    
    def _find_next_unprocessed(self, start_index: int) -> int:
        """Find next unprocessed image starting from index."""
        for i in range(start_index, len(self.all_test_images)):
            fname = self.all_test_images[i][0]
            if not self.dataset_manager.is_processed(fname) and not self.dataset_manager.is_skipped(fname):
                return i
        return len(self.all_test_images)  # All done
    
    def get_current_test_image(self) -> Tuple[Optional[np.ndarray], str, bool]:
        """Get current test image, filename, and whether it's defective."""
        if self.current_index >= len(self.all_test_images):
            return None, "All images processed!", False
        
        fname, path, is_defective = self.all_test_images[self.current_index]
        img = cv2.imread(path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img, fname, is_defective
    
    def get_current_mask_preview(self) -> Optional[np.ndarray]:
        """Get mask preview for current image."""
        if self.current_index >= len(self.all_test_images):
            return None
        
        fname, path, is_defective = self.all_test_images[self.current_index]
        
        if is_defective:
            mask = self.mask_generator.generate_mask(fname)
        else:
            # Empty mask for good images
            img = cv2.imread(path)
            if img is None:
                return None
            mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
        
        # Convert to RGB for display (black and white)
        mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
        return mask_rgb
    
    def get_auto_match_suggestion(self) -> Tuple[str, float]:
        """Get auto-match suggestion for current image."""
        if self.current_index >= len(self.all_test_images):
            return "", 0.0
        
        _, path, _ = self.all_test_images[self.current_index]
        matches = self.matcher.match(path, top_k=1)
        
        if matches:
            return matches[0][0], matches[0][1] * 100
        return "", 0.0
    
    def get_reference_gallery(self) -> List[Tuple[np.ndarray, str]]:
        """Get all reference images as gallery items."""
        gallery = []
        for ref_name in self.matcher.reference_images:
            thumb = self.matcher.reference_thumbnails.get(ref_name)
            if thumb is not None:
                gallery.append((thumb, ref_name))
        return gallery
    
    def save_current(self, selected_ref_index: int) -> str:
        """Save current mapping and move to next image."""
        if self.current_index >= len(self.all_test_images):
            return "No more images to process!"
        
        if selected_ref_index is None or selected_ref_index < 0:
            return "Please select a reference image first!"
        
        fname, path, is_defective = self.all_test_images[self.current_index]
        ref_name = self.matcher.reference_images[selected_ref_index]
        ref_path = str(self.matcher.get_reference_image_path(ref_name))
        
        # Get mask
        if is_defective:
            mask = self.mask_generator.generate_mask(fname)
        else:
            img = cv2.imread(path)
            mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
        
        # Save
        output_name, split = self.dataset_manager.save_entry(path, ref_path, mask, fname)
        
        # Move to next
        self.current_index = self._find_next_unprocessed(self.current_index + 1)
        
        return f"Saved as {output_name} -> {split}"
    
    def skip_current(self) -> str:
        """Skip current image and move to next."""
        if self.current_index >= len(self.all_test_images):
            return "No more images to process!"
        
        fname = self.all_test_images[self.current_index][0]
        self.dataset_manager.skip_entry(fname)
        
        self.current_index = self._find_next_unprocessed(self.current_index + 1)
        return f"Skipped {fname}"
    
    def undo_last_action(self) -> str:
        """Undo the last save action."""
        undone = self.dataset_manager.undo_last()
        if undone:
            # Find the image in our list and go back to it
            for i, (fname, _, _) in enumerate(self.all_test_images):
                if fname == undone:
                    self.current_index = i
                    break
            return f"Undone: {undone}"
        return "Nothing to undo!"
    
    def get_progress_text(self) -> str:
        """Get progress status text."""
        stats = self.dataset_manager.get_stats()
        total = len(self.all_test_images)
        remaining = total - stats['processed'] - stats['skipped']
        
        return (f"Progress: {stats['processed']}/{total} saved | "
                f"Skipped: {stats['skipped']} | Remaining: {remaining} | "
                f"Train: {stats['train']} | Test: {stats['test']} | Val: {stats['val']}")
    
    def create_ui(self) -> gr.Blocks:
        """Create and return the Gradio interface."""
        
        with gr.Blocks(title="ChangeNet Dataset Tool", theme=gr.themes.Soft()) as app:
            gr.Markdown("# 🖼️ Visual ChangeNet Dataset Preparation Tool")
            
            # State for selected reference
            selected_ref = gr.State(value=None)
            
            # Progress bar
            progress_text = gr.Markdown(self.get_progress_text())
            
            with gr.Row():
                # Left panel - Reference gallery
                with gr.Column(scale=1):
                    gr.Markdown("### Reference Images (Click to Select)")
                    ref_gallery = gr.Gallery(
                        value=self.get_reference_gallery(),
                        columns=3,
                        height=500,
                        object_fit="cover",
                        show_label=False,
                        allow_preview=False
                    )
                    selected_ref_display = gr.Markdown("**Selected:** None")
                
                # Right panel - Test image and mask
                with gr.Column(scale=2):
                    # Current image info
                    current_info = gr.Markdown("### Current Test Image")
                    
                    with gr.Row():
                        test_image = gr.Image(
                            label="Test Image",
                            height=300,
                            width=300,
                            show_label=True
                        )
                        mask_preview = gr.Image(
                            label="Mask Preview",
                            height=300,
                            width=300,
                            show_label=True
                        )
                    
                    # Auto-match suggestion
                    auto_match_text = gr.Markdown("**Auto-match suggestion:** Loading...")
                    
                    # Action buttons
                    with gr.Row():
                        save_btn = gr.Button("💾 Save", variant="primary", size="lg")
                        skip_btn = gr.Button("⏭️ Skip", variant="secondary", size="lg")
                        undo_btn = gr.Button("↩️ Undo Last", variant="stop", size="lg")
                    
                    # Status message
                    status_msg = gr.Markdown("")
            
            # ===== Event Handlers =====
            
            def update_display():
                """Update all display elements."""
                img, fname, is_defective = self.get_current_test_image()
                mask = self.get_current_mask_preview()
                
                if img is None:
                    info = "### ✅ All images processed!"
                    auto_text = ""
                else:
                    defect_tag = "🔴 Defective" if is_defective else "🟢 Good"
                    info = f"### {fname} ({defect_tag})"
                    
                    ref_name, confidence = self.get_auto_match_suggestion()
                    auto_text = f"**Auto-match suggestion:** {ref_name} ({confidence:.1f}% confidence)"
                
                progress = self.get_progress_text()
                
                return img, mask, info, auto_text, progress
            
            def on_gallery_select(evt: gr.SelectData):
                """Handle reference image selection."""
                idx = evt.index
                ref_name = self.matcher.reference_images[idx]
                return idx, f"**Selected:** {ref_name}"
            
            def on_save(sel_ref):
                """Handle save button click."""
                msg = self.save_current(sel_ref)
                img, mask, info, auto_text, progress = update_display()
                return img, mask, info, auto_text, progress, msg, None, "**Selected:** None"
            
            def on_skip():
                """Handle skip button click."""
                msg = self.skip_current()
                img, mask, info, auto_text, progress = update_display()
                return img, mask, info, auto_text, progress, msg
            
            def on_undo():
                """Handle undo button click."""
                msg = self.undo_last_action()
                img, mask, info, auto_text, progress = update_display()
                return img, mask, info, auto_text, progress, msg
            
            # Connect events
            ref_gallery.select(
                on_gallery_select,
                outputs=[selected_ref, selected_ref_display]
            )
            
            save_btn.click(
                on_save,
                inputs=[selected_ref],
                outputs=[test_image, mask_preview, current_info, auto_match_text, 
                        progress_text, status_msg, selected_ref, selected_ref_display]
            )
            
            skip_btn.click(
                on_skip,
                outputs=[test_image, mask_preview, current_info, auto_match_text,
                        progress_text, status_msg]
            )
            
            undo_btn.click(
                on_undo,
                outputs=[test_image, mask_preview, current_info, auto_match_text,
                        progress_text, status_msg]
            )
            
            # Initial load
            app.load(
                update_display,
                outputs=[test_image, mask_preview, current_info, auto_match_text, progress_text]
            )
        
        return app
# ============================================================================
# Main Entry Point
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description='Visual ChangeNet Dataset Preparation Tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
    python changenet_dataset_tool.py \\
        --coco-json ./defective/_annotations.coco.json \\
        --reference-folder ./reference_designs \\
        --good-folder ./good_mats \\
        --output-folder ./changenet_dataset
        """
    )
    
    parser.add_argument('--coco-json', required=True,
                        help='Path to COCO format annotations JSON (from Roboflow)')
    parser.add_argument('--reference-folder', required=True,
                        help='Folder containing reference/golden images')
    parser.add_argument('--good-folder', required=True,
                        help='Folder containing good (non-defective) test images')
    parser.add_argument('--output-folder', required=True,
                        help='Output folder for the ChangeNet dataset')
    parser.add_argument('--port', type=int, default=7860,
                        help='Port to run the Gradio server on (default: 7860)')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.coco_json):
        print(f"Error: COCO JSON file not found: {args.coco_json}")
        return 1
    
    if not os.path.isdir(args.reference_folder):
        print(f"Error: Reference folder not found: {args.reference_folder}")
        return 1
    
    if not os.path.isdir(args.good_folder):
        print(f"Error: Good images folder not found: {args.good_folder}")
        return 1
    
    print("=" * 60)
    print("Visual ChangeNet Dataset Preparation Tool")
    print("=" * 60)
    print(f"COCO JSON:        {args.coco_json}")
    print(f"Reference folder: {args.reference_folder}")
    print(f"Good folder:      {args.good_folder}")
    print(f"Output folder:    {args.output_folder}")
    print("=" * 60)
    
    # Create and launch UI
    ui = DatasetToolUI(
        coco_json_path=args.coco_json,
        reference_folder=args.reference_folder,
        good_folder=args.good_folder,
        output_folder=args.output_folder
    )
    
    app = ui.create_ui()
    app.launch(server_port=args.port, share=False)
    
    return 0
if __name__ == '__main__':
    exit(main())

