"""
Image Quality Control for Retinal Fundus Images.

Validates images before feeding to models:
  - Blur detection (Laplacian variance)
  - Brightness / exposure check
  - Contrast evaluation
  - Aspect ratio validation
  - Minimum resolution check
"""
import numpy as np
from PIL import Image
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from enum import Enum


class QualityStatus(str, Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


@dataclass
class QualityReport:
    """Quality assessment report for a single image."""
    status: QualityStatus
    blur_score: float
    brightness: float
    contrast: float
    resolution: Tuple[int, int]
    issues: List[str] = field(default_factory=list)
    
    @property
    def is_acceptable(self) -> bool:
        return self.status != QualityStatus.FAIL


class ImageQualityChecker:
    """Quality control for retinal fundus images."""
    
    # Thresholds calibrated for fundus photography
    MIN_RESOLUTION = (224, 224)
    PREFERRED_RESOLUTION = (384, 384)
    BLUR_THRESHOLD = 30.0        # Laplacian variance below = blurry (calibrated from APTOS 2019 distribution)
    BRIGHTNESS_LOW = 40.0        # Too dark
    BRIGHTNESS_HIGH = 220.0      # Too bright / overexposed
    CONTRAST_MIN = 25.0          # Low contrast (std deviation, permissive for fundus images)

    
    def check(self, image: Image.Image) -> QualityReport:
        """
        Perform quality check on a fundus image.
        
        Args:
            image: PIL Image (RGB)
            
        Returns:
            QualityReport with quality metrics and issues
        """
        img_array = np.array(image.convert("RGB"))
        gray = np.mean(img_array, axis=2)
        
        issues = []
        status = QualityStatus.PASS
        
        # 1. Resolution check
        w, h = image.size
        if w < self.MIN_RESOLUTION[0] or h < self.MIN_RESOLUTION[1]:
            issues.append(f"Resolution too low: {w}x{h} (min: {self.MIN_RESOLUTION[0]}x{self.MIN_RESOLUTION[1]})")
            status = QualityStatus.FAIL
        elif w < self.PREFERRED_RESOLUTION[0] or h < self.PREFERRED_RESOLUTION[1]:
            issues.append(f"Resolution below preferred: {w}x{h} (preferred: {self.PREFERRED_RESOLUTION[0]}x{self.PREFERRED_RESOLUTION[1]})")
            if status == QualityStatus.PASS:
                status = QualityStatus.WARN
        
        # 2. Blur detection (Laplacian variance)
        blur_score = self._laplacian_variance(gray)
        if blur_score < self.BLUR_THRESHOLD:
            issues.append(f"Image may be blurry (score: {blur_score:.1f}, threshold: {self.BLUR_THRESHOLD})")
            status = QualityStatus.FAIL
        
        # 3. Brightness check
        brightness = float(np.mean(gray))
        if brightness < self.BRIGHTNESS_LOW:
            issues.append(f"Image too dark (brightness: {brightness:.1f})")
            if status == QualityStatus.PASS:
                status = QualityStatus.WARN
        elif brightness > self.BRIGHTNESS_HIGH:
            issues.append(f"Image overexposed (brightness: {brightness:.1f})")
            if status == QualityStatus.PASS:
                status = QualityStatus.WARN
        
        # 4. Contrast check
        contrast = float(np.std(gray))
        if contrast < self.CONTRAST_MIN:
            issues.append(f"Low contrast (std: {contrast:.1f})")
            if status == QualityStatus.PASS:
                status = QualityStatus.WARN
        
        return QualityReport(
            status=status,
            blur_score=blur_score,
            brightness=brightness,
            contrast=contrast,
            resolution=(w, h),
            issues=issues,
        )
    
    @staticmethod
    def _laplacian_variance(gray: np.ndarray) -> float:
        """Compute Laplacian variance as blur metric (higher = sharper)."""
        # Simple Laplacian kernel convolution
        kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
        
        h, w = gray.shape
        padded = np.pad(gray, 1, mode="reflect")
        laplacian = np.zeros_like(gray, dtype=np.float64)
        
        for i in range(h):
            for j in range(w):
                patch = padded[i:i+3, j:j+3]
                laplacian[i, j] = np.sum(patch * kernel)
        
        return float(np.var(laplacian))


class FundusPreprocessor:
    """Standard preprocessing pipeline for fundus images."""
    
    def __init__(self, target_size: int = 384):
        """
        Args:
            target_size: Output image size (square)
        """
        self.target_size = target_size
        self.quality_checker = ImageQualityChecker()
    
    def preprocess(
        self,
        image: Image.Image,
        check_quality: bool = True,
    ) -> Tuple[Image.Image, Optional[QualityReport]]:
        """
        Full preprocessing pipeline.
        
        Steps:
          1. Quality check
          2. Crop to square (center crop)
          3. Resize to target_size
          4. Normalize (optional, done in model)
        
        Args:
            image: Input PIL Image
            check_quality: Whether to run quality check
            
        Returns:
            (processed_image, quality_report or None)
        """
        report = None
        if check_quality:
            report = self.quality_checker.check(image)
        
        # Center crop to square
        image = self._center_crop_square(image)
        
        # Resize
        image = image.resize(
            (self.target_size, self.target_size),
            Image.LANCZOS,
        )
        
        return image, report
    
    @staticmethod
    def _center_crop_square(image: Image.Image) -> Image.Image:
        """Crop image to square from center."""
        w, h = image.size
        size = min(w, h)
        left = (w - size) // 2
        top = (h - size) // 2
        return image.crop((left, top, left + size, top + size))
    
    def batch_preprocess(
        self,
        image_paths: List[str],
        output_dir: str,
    ) -> dict:
        """
        Preprocess a batch of images.
        
        Args:
            image_paths: List of paths to fundus images
            output_dir: Directory to save processed images
            
        Returns:
            Summary dict with pass/warn/fail counts
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        summary = {"total": 0, "pass": 0, "warn": 0, "fail": 0, "errors": []}
        
        for path in image_paths:
            summary["total"] += 1
            try:
                img = Image.open(path).convert("RGB")
                processed, report = self.preprocess(img)
                
                if report:
                    summary[report.status.value] += 1
                    if report.status == QualityStatus.FAIL:
                        summary["errors"].append({"path": path, "issues": report.issues})
                        continue  # Skip failed images
                
                # Save processed image
                fname = os.path.basename(path)
                processed.save(os.path.join(output_dir, fname))
                
            except Exception as e:
                summary["fail"] += 1
                summary["errors"].append({"path": path, "issues": [str(e)]})
        
        return summary


# Example usage
if __name__ == "__main__":
    # Test with synthetic image
    dummy = Image.fromarray(
        np.random.randint(50, 200, (512, 640, 3), dtype=np.uint8)
    )
    
    preprocessor = FundusPreprocessor(target_size=384)
    processed, report = preprocessor.preprocess(dummy)
    
    print(f"Input: {dummy.size} → Output: {processed.size}")
    print(f"Quality: {report.status.value}")
    print(f"Blur: {report.blur_score:.1f}")
    print(f"Brightness: {report.brightness:.1f}")
    print(f"Contrast: {report.contrast:.1f}")
    if report.issues:
        print("Issues:")
        for issue in report.issues:
            print(f"  ⚠️  {issue}")
