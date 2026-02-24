"""
Ben Graham's Preprocessing for Retinal Fundus Images.

This is THE STANDARD preprocessing used by top competitors in diabetic retinopathy
detection competitions. It normalizes illumination and highlights lesions.

Reference: Ben Graham's Kaggle solution (2015 DR competition winner)
"""
import numpy as np
from PIL import Image, ImageFilter
import cv2
from typing import Tuple


class BenGrahamPreprocessor:
    """
    Ben Graham's preprocessing for fundus images.
    
    Steps:
      1. Subtract local average color (Gaussian blur subtraction)
      2. Clip values to remove extreme outliers
      3. Add constant to bring to valid range [0, 255]
      4. Standardize illumination
    
    This method:
      - Reduces variation due to different lighting/cameras
      - Highlights microaneurysms, exudates, and hemorrhages
      - Makes the dataset more consistent
    """
    
    def __init__(
        self,
        scale: int = 300,
        sigma: int = 10,
        clip_limit: float = 5.0,
    ):
        """
        Args:
            scale: Target size for processing (images scaled to this, then back)
            sigma: Gaussian blur sigma for local average subtraction
            clip_limit: Clipping threshold (std deviations from mean)
        """
        self.scale = scale
        self.sigma = sigma
        self.clip_limit = clip_limit
    
    def preprocess(self, image: Image.Image) -> Image.Image:
        """
        Apply Ben Graham's preprocessing to a fundus image.
        
        Args:
            image: PIL Image (RGB)
            
        Returns:
            Preprocessed PIL Image (RGB)
        """
        # Convert to numpy array
        img = np.array(image, dtype=np.float64)
        
        # Original size
        orig_h, orig_w = img.shape[:2]
        
        # Resize to processing scale (preserves aspect ratio)
        aspect_ratio = orig_w / orig_h
        if aspect_ratio > 1:
            new_w = self.scale
            new_h = int(self.scale / aspect_ratio)
        else:
            new_h = self.scale
            new_w = int(self.scale * aspect_ratio)
        
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # Apply Ben Graham method
        img = self._ben_graham_transform(img)
        
        # Resize back to original size
        img = cv2.resize(img, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        
        # Convert back to PIL
        img = np.clip(img, 0, 255).astype(np.uint8)
        return Image.fromarray(img)
    
    def _ben_graham_transform(self, img: np.ndarray) -> np.ndarray:
        """Core Ben Graham transformation."""
        # Step 1: Subtract local average color (Gaussian blur)
        # This removes global illumination variations
        blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=self.sigma, sigmaY=self.sigma)
        img = img - blurred
        
        # Step 2: Add constant to bring to valid range
        # (After subtraction, values can be negative)
        img = img + 128
        
        # Step 3: Clip extreme values (outliers)
        # This removes artifacts and noise
        mean = np.mean(img)
        std = np.std(img)
        img = np.clip(img, mean - self.clip_limit * std, mean + self.clip_limit * std)
        
        # Step 4: Rescale to [0, 255]
        img_min = img.min()
        img_max = img.max()
        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min) * 255.0
        
        return img
    
    def preprocess_with_circle_crop(
        self,
        image: Image.Image,
        crop_margin: float = 0.05,
    ) -> Image.Image:
        """
        Preprocess with additional circular cropping.
        
        Many fundus images have black borders. This:
          1. Detects the circular retinal area
          2. Crops to that area (with margin)
          3. Applies Ben Graham preprocessing
        
        Args:
            image: PIL Image (RGB)
            crop_margin: Margin to add around detected circle (fraction of radius)
            
        Returns:
            Preprocessed and cropped PIL Image
        """
        # Convert to numpy
        img = np.array(image)
        
        # Detect circle (retinal area)
        circle_mask = self._detect_circle(img)
        
        # Crop to circle bounding box
        y_indices, x_indices = np.where(circle_mask)
        if len(y_indices) == 0 or len(x_indices) == 0:
            # Fallback: no circle detected, use full image
            return self.preprocess(image)
        
        y_min, y_max = y_indices.min(), y_indices.max()
        x_min, x_max = x_indices.min(), x_indices.max()
        
        # Add margin
        h, w = img.shape[:2]
        margin_y = int((y_max - y_min) * crop_margin)
        margin_x = int((x_max - x_min) * crop_margin)
        
        y_min = max(0, y_min - margin_y)
        y_max = min(h, y_max + margin_y)
        x_min = max(0, x_min - margin_x)
        x_max = min(w, x_max + margin_x)
        
        # Crop
        cropped = img[y_min:y_max, x_min:x_max]
        cropped_pil = Image.fromarray(cropped)
        
        # Apply Ben Graham preprocessing
        return self.preprocess(cropped_pil)
    
    @staticmethod
    def _detect_circle(img: np.ndarray) -> np.ndarray:
        """
        Detect the circular retinal area in fundus image.
        
        Returns binary mask of circle.
        """
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
        # Threshold to find non-black pixels
        _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        
        # Find largest contour (retinal circle)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            # No contour found, return full mask
            return np.ones(gray.shape, dtype=bool)
        
        # Get largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Create mask
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(mask, [largest_contour], -1, 255, -1)
        
        return mask > 0


# Example usage
if __name__ == "__main__":
    # Test with random image
    dummy = Image.fromarray(
        np.random.randint(50, 200, (1024, 1024, 3), dtype=np.uint8)
    )
    
    preprocessor = BenGrahamPreprocessor()
    processed = preprocessor.preprocess(dummy)
    
    print(f"Input shape: {dummy.size}")
    print(f"Output shape: {processed.size}")
    print("✅ Ben Graham preprocessing successful")
    
    # With circle crop
    processed_cropped = preprocessor.preprocess_with_circle_crop(dummy)
    print(f"Output shape (with crop): {processed_cropped.size}")
