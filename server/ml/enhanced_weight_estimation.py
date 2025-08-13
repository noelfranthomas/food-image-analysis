#!/usr/bin/env python3
"""
Enhanced Weight Estimation Module
Implements multiple advanced techniques for accurate food weight estimation
"""

import numpy as np
import cv2
import torch
from typing import Dict, List, Tuple, Optional
from scipy import ndimage
from sklearn.linear_model import LinearRegression
import math
import time

class EnhancedWeightEstimator:
    def __init__(self, density_db: Dict):
        self.density_db = density_db
        
        # Standard reference sizes (in cm)
        self.reference_sizes = {
            "plate": {"diameter": 26.0, "variations": [20.0, 23.0, 26.0, 30.0]},  # Standard dinner plates
            "fork": {"length": 19.0, "variations": [18.0, 19.0, 20.0]},
            "knife": {"length": 22.0, "variations": [20.0, 22.0, 24.0]},
            "spoon": {"length": 18.0, "variations": [16.0, 18.0, 20.0]},
            "hand": {"width": 8.5, "variations": [7.5, 8.5, 9.5]},  # Average adult hand width
            "coin": {"diameter": 2.4},  # Quarter diameter
            "credit_card": {"width": 8.56, "height": 5.398}
        }
        
        # Food-specific shape models
        self.shape_models = {
            "burger": {"shape": "cylinder", "height_ratio": 0.5},  # height = 0.5 * diameter
            "fries": {"shape": "rectangular", "aspect_ratio": 8.0},  # length = 8 * width
            "bun": {"shape": "hemisphere", "height_ratio": 0.4},
            "patty": {"shape": "disc", "thickness": 1.5},  # cm
            "cheese": {"shape": "square", "thickness": 0.3},
            "lettuce": {"shape": "irregular", "thickness": 0.3},
            "tomato": {"shape": "disc", "thickness": 0.8},
            "apple": {"shape": "sphere", "size_range": [6.0, 9.0]},  # diameter in cm
            "banana": {"shape": "curved_cylinder", "length_range": [15.0, 20.0]},
            "bread": {"shape": "rectangular", "thickness": 1.2}
        }
        
        # Texture-based density adjustments
        self.texture_density_factors = {
            "crispy": 0.8,  # Less dense (fries, chips)
            "fluffy": 0.7,  # Less dense (bread, buns)
            "compact": 1.2,  # More dense (meat patties)
            "layered": 0.9,  # Medium density
            "solid": 1.0    # Standard density
        }
        
    def detect_reference_objects(self, image: np.ndarray, boxes: np.ndarray, labels: List[str]) -> Optional[float]:
        """Detect reference objects (plates, utensils) to establish scale"""
        start_time = time.time()
        
        # Look for common reference objects in the detected items
        reference_found = None
        pixels_per_cm = None
        
        for i, (box, label) in enumerate(zip(boxes, labels)):
            label_lower = label.lower()
            
            # Check if this is a reference object
            for ref_name, ref_info in self.reference_sizes.items():
                if ref_name in label_lower:
                    # Calculate size in pixels
                    box_width = box[2] - box[0]
                    box_height = box[3] - box[1]
                    max_dim = max(box_width, box_height)
                    
                    # Get reference size
                    if "diameter" in ref_info:
                        ref_size_cm = ref_info["diameter"]
                    elif "length" in ref_info:
                        ref_size_cm = ref_info["length"]
                    elif "width" in ref_info:
                        ref_size_cm = ref_info["width"]
                    else:
                        continue
                    
                    # Calculate scale
                    pixels_per_cm = max_dim / ref_size_cm
                    reference_found = ref_name
                    break
            
            if pixels_per_cm:
                break
        
        # If no reference found, try to detect plates using circular Hough transform
        if not pixels_per_cm:
            pixels_per_cm = self._detect_plate_hough(image)
        
        if pixels_per_cm:
            print(f"    → Reference detection time: {time.time() - start_time:.3f}s")
        
        return pixels_per_cm
    
    def _detect_plate_hough(self, image: np.ndarray) -> Optional[float]:
        """Use Hough circles to detect plates"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Apply edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Detect circles
        circles = cv2.HoughCircles(edges, cv2.HOUGH_GRADIENT, dp=1, minDist=100,
                                  param1=50, param2=30, minRadius=50, maxRadius=300)
        
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            
            # Find the largest circle (likely a plate)
            largest_radius = 0
            for (x, y, r) in circles:
                if r > largest_radius:
                    largest_radius = r
            
            # Estimate scale based on standard plate sizes
            if largest_radius > 0:
                # Assume it's a standard dinner plate (26cm diameter)
                diameter_pixels = largest_radius * 2
                pixels_per_cm = diameter_pixels / 26.0
                return pixels_per_cm
        
        return None
    
    def estimate_volume_from_depth(self, mask: np.ndarray, depth_map: np.ndarray, 
                                  box: np.ndarray, pixels_per_cm: float) -> float:
        """Estimate volume using depth map and mask"""
        
        # Extract depth values within mask
        mask_bool = mask.astype(bool)
        depth_in_mask = depth_map[mask_bool]
        
        if len(depth_in_mask) == 0:
            return 0.0
        
        # Calculate surface area in cm²
        pixel_area_cm2 = (1.0 / pixels_per_cm) ** 2
        surface_area_cm2 = np.sum(mask_bool) * pixel_area_cm2
        
        # Estimate height variation from depth map
        depth_min = np.percentile(depth_in_mask, 5)  # Remove outliers
        depth_max = np.percentile(depth_in_mask, 95)
        depth_range = depth_max - depth_min
        
        # Convert depth range to cm (calibrated estimate)
        # This assumes depth map gives relative values
        estimated_height_cm = depth_range * 0.1  # Scaling factor to be calibrated
        
        # Apply shape-specific volume calculation
        volume_cm3 = surface_area_cm2 * estimated_height_cm
        
        return volume_cm3
    
    def analyze_food_texture(self, image: np.ndarray, mask: np.ndarray) -> str:
        """Analyze food texture to adjust density estimates"""
        
        # Extract region of interest
        mask_bool = mask.astype(bool)
        y_coords, x_coords = np.where(mask_bool)
        
        if len(y_coords) == 0:
            return "solid"
        
        min_y, max_y = y_coords.min(), y_coords.max()
        min_x, max_x = x_coords.min(), x_coords.max()
        
        roi = image[min_y:max_y, min_x:max_x]
        
        # Calculate texture features
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        
        # Measure local variance (texture roughness)
        variance = cv2.Laplacian(gray_roi, cv2.CV_64F).var()
        
        # Classify texture based on variance
        if variance > 1000:
            return "crispy"  # High texture (fries, crispy foods)
        elif variance > 500:
            return "layered"  # Medium texture
        elif variance > 200:
            return "fluffy"  # Soft texture (bread)
        else:
            return "compact"  # Smooth texture (meat, cheese)
    
    def estimate_weight_advanced(self, mask: np.ndarray, box: np.ndarray, 
                               depth_map: np.ndarray, image: np.ndarray,
                               ingredient_type: str, expected_weight: float,
                               detected_scale: Optional[float] = None) -> Dict:
        """Advanced weight estimation using multiple techniques"""
        weight_start = time.time()
        
        # Get base properties
        mask_bool = mask.astype(bool)
        mask_pixels = np.sum(mask_bool)
        
        if mask_pixels == 0:
            return {
                "weight_g": expected_weight * 0.5,
                "confidence": 0.1,
                "method": "fallback"
            }
        
        # Method 1: Reference object scaling
        if detected_scale:
            pixels_per_cm = detected_scale
            confidence_scale = 0.9
        else:
            # Estimate from expected size
            box_width = box[2] - box[0]
            estimated_width_cm = 10.0  # Default assumption
            if ingredient_type in self.shape_models:
                if "size_range" in self.shape_models[ingredient_type]:
                    estimated_width_cm = np.mean(self.shape_models[ingredient_type]["size_range"])
            pixels_per_cm = box_width / estimated_width_cm
            confidence_scale = 0.5
        
        # Calculate area in cm²
        area_cm2 = mask_pixels / (pixels_per_cm ** 2)
        
        # Method 2: Shape-specific volume estimation
        shape_info = self.shape_models.get(ingredient_type, {"shape": "disc", "thickness": 2.0})
        
        if shape_info["shape"] == "cylinder":
            # Burger, similar cylindrical foods
            radius_cm = np.sqrt(area_cm2 / np.pi)
            height_cm = radius_cm * shape_info.get("height_ratio", 0.5)
            volume_cm3 = np.pi * radius_cm**2 * height_cm
            
        elif shape_info["shape"] == "hemisphere":
            # Buns, dome-shaped foods
            radius_cm = np.sqrt(area_cm2 / np.pi)
            volume_cm3 = (2/3) * np.pi * radius_cm**3
            
        elif shape_info["shape"] == "disc":
            # Patties, cheese slices, tomato slices
            thickness_cm = shape_info.get("thickness", 1.0)
            volume_cm3 = area_cm2 * thickness_cm
            
        elif shape_info["shape"] == "rectangular":
            # Fries, bread slices
            # Assume aspect ratio to get dimensions
            aspect_ratio = shape_info.get("aspect_ratio", 2.0)
            width_cm = np.sqrt(area_cm2 / aspect_ratio)
            length_cm = width_cm * aspect_ratio
            thickness_cm = shape_info.get("thickness", 1.0)
            volume_cm3 = area_cm2 * thickness_cm
            
        elif shape_info["shape"] == "sphere":
            # Fruits like apples
            radius_cm = np.sqrt(area_cm2 / np.pi)  # From circular projection
            volume_cm3 = (4/3) * np.pi * radius_cm**3
            
        else:
            # Default disc shape
            thickness_cm = 2.0
            volume_cm3 = area_cm2 * thickness_cm
        
        # Method 3: Depth-based volume refinement
        if depth_map is not None:
            depth_volume = self.estimate_volume_from_depth(mask, depth_map, box, pixels_per_cm)
            if depth_volume > 0:
                # Blend with shape-based estimate
                volume_cm3 = 0.6 * volume_cm3 + 0.4 * depth_volume
                confidence_scale += 0.1
        
        # Method 4: Texture-based density adjustment
        texture = self.analyze_food_texture(image, mask)
        texture_factor = self.texture_density_factors.get(texture, 1.0)
        
        # Get base density from density database
        base_density = self.density_db.get(ingredient_type, 1.0)
        adjusted_density = base_density * texture_factor
        
        # Calculate weight
        calculated_weight = volume_cm3 * adjusted_density
        
        # Method 5: Multi-estimate fusion
        estimates = []
        weights = []
        
        # Shape-based estimate
        estimates.append(calculated_weight)
        weights.append(confidence_scale)
        
        # Expected weight estimate
        estimates.append(expected_weight)
        weights.append(0.3)
        
        # Size-proportional estimate (compare to typical sizes)
        if ingredient_type == "burger":
            # Typical burger is 150-200g
            size_factor = area_cm2 / 50.0  # 50 cm² is typical burger area
            estimates.append(175 * size_factor)
            weights.append(0.4)
        elif ingredient_type == "fries":
            # Typical serving is 80-120g
            size_factor = area_cm2 / 80.0  # 80 cm² is typical fries area
            estimates.append(100 * size_factor)
            weights.append(0.4)
        
        # Weighted average of all estimates
        weights = np.array(weights)
        weights = weights / weights.sum()
        final_weight = np.sum(np.array(estimates) * weights)
        
        # Apply reasonable bounds
        min_weight = expected_weight * 0.3
        max_weight = expected_weight * 3.0
        final_weight = np.clip(final_weight, min_weight, max_weight)
        
        # Calculate confidence score
        confidence = min(1.0, confidence_scale * (1.0 - np.std(estimates) / np.mean(estimates)))
        
        # Log timing for detailed weight estimation
        elapsed = time.time() - weight_start
        if elapsed > 0.1:  # Only log if it takes more than 100ms
            print(f"      → Weight estimation for {ingredient_type}: {elapsed:.3f}s")
        
        return {
            "weight_g": final_weight,
            "confidence": confidence,
            "method": "advanced_multi_method",
            "volume_cm3": volume_cm3,
            "area_cm2": area_cm2,
            "texture": texture,
            "density_g_cm3": adjusted_density,
            "estimation_time_ms": round(elapsed * 1000, 1)
        }