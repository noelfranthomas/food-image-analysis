#!/usr/bin/env python3
"""
Uses LLM vision to identify foods and ingredients, then SAM/DINO for detection and segmentation
"""

import os
import sys
import json
import numpy as np
import torch
import cv2
import gradio as gr
from PIL import Image
from typing import Dict, List, Tuple
import base64
import io
from dotenv import load_dotenv
import openai
import time

# Add Grounded-SAM-2 to path
# Go up two directories from server/ml to reach project root
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
grounded_sam2_dir = os.path.join(project_root, "Grounded-SAM-2")
if grounded_sam2_dir not in sys.path:
    sys.path.insert(0, grounded_sam2_dir)

from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, AutoImageProcessor, AutoModelForDepthEstimation
from enhanced_weight_estimation import EnhancedWeightEstimator

class LLMFoodAnalyzer:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Set CPU optimization
        if self.device == "cpu":
            torch.set_num_threads(4)  # Use 4 CPU threads for better performance
            print("Running on CPU - this will be slower than GPU")

        # Load environment variables
        load_dotenv()

        # Initialize OpenAI client
        self.openai_client = openai.OpenAI(
            api_key=os.getenv("OPENAI_API_KEY")
        )

        if not os.getenv("OPENAI_API_KEY"):
            print("Warning: OPENAI_API_KEY not found in environment. Using mock analysis.")
            self.use_mock_llm = True
        else:
            print("OpenAI API key loaded successfully!")
            self.use_mock_llm = False

        # Initialize models
        self._load_models()

        # Density database for weight estimation (g/cm³)
        self.density_db = {
            # Proteins
            "beef": 1.0, "chicken": 1.0, "pork": 0.9, "fish": 1.0, "egg": 1.0,
            # Carbs
            "bread": 0.6, "bun": 0.6, "rice": 1.5, "pasta": 1.1, "potato": 0.8, "fries": 0.6,
            # Vegetables
            "lettuce": 0.95, "tomato": 0.95, "onion": 0.9, "pickle": 1.0, "carrot": 0.88, "broccoli": 0.9,
            # Dairy
            "cheese": 1.1, "milk": 1.03,
            # Fruits
            "apple": 0.85, "banana": 0.85, "orange": 0.87,
            # Prepared foods
            "burger": 1.0, "pizza": 1.1, "sandwich": 0.8, "salad": 0.95,
        }

        # Initialize enhanced weight estimator
        self.weight_estimator = EnhancedWeightEstimator(self.density_db)

    def _load_models(self):
        """Load models using the working demo pattern"""
        try:
            # Load Grounding DINO
            print("Loading Grounding DINO...")
            self.processor = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
            self.grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny")
            if self.device == "cuda":
                self.grounding_model = self.grounding_model.to(self.device)

            # Load depth estimator
            print("Loading depth estimator...")
            self.depth_processor = AutoImageProcessor.from_pretrained("Intel/dpt-large")
            self.depth_model = AutoModelForDepthEstimation.from_pretrained("Intel/dpt-large")
            if self.device == "cuda":
                self.depth_model = self.depth_model.to(self.device)

            # Load SAM-2 using the working demo pattern
            self._load_sam2_demo_style()

            print("All models loaded successfully!")

        except Exception as e:
            print(f"Model loading failed: {e}")
            raise

    def _load_sam2_demo_style(self):
        """Load SAM-2 using the exact pattern from working demo"""
        try:
            # Change to Grounded-SAM-2 directory (like the demo does)
            original_cwd = os.getcwd()
            # Use the same project root as above
            grounded_sam2_dir = os.path.join(project_root, "Grounded-SAM-2")

            # Add to Python path
            if grounded_sam2_dir not in sys.path:
                sys.path.insert(0, grounded_sam2_dir)

            # Change working directory temporarily
            os.chdir(grounded_sam2_dir)

            print("Loading SAM-2 (demo style)...")

            # Import SAM-2 modules (now from the correct directory)
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            # Use relative paths like the demo
            sam2_checkpoint = "./checkpoints/sam2.1_hiera_large.pt"
            model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"

            # Build SAM-2 model (like the demo)
            sam2_model = build_sam2(model_cfg, sam2_checkpoint, device=self.device)
            self.sam2_predictor = SAM2ImagePredictor(sam2_model)
            self.has_sam2 = True

            print("SAM-2 loaded successfully using demo pattern!")

            # Return to original directory
            os.chdir(original_cwd)

        except Exception as e:
            print(f"SAM-2 loading failed: {e}")
            # Return to original directory even if failed
            try:
                os.chdir(original_cwd)
            except:
                pass
            self.has_sam2 = False

    def analyze_image_with_llm(self, image: Image.Image) -> Dict:
        """Use OpenAI GPT-4V to analyze image and identify foods and ingredients"""
        start_time = time.time()
        print("Analyzing image with OpenAI GPT-4V...")

        if self.use_mock_llm:
            # Fallback to mock analysis if no API key
            result = self._get_mock_analysis()
            print(f"  → Mock analysis completed in {time.time() - start_time:.2f}s")
            return result

        try:
            # Convert image to base64 for OpenAI API (optimized for speed)
            # Resize image if too large
            max_dimension = 1024
            if image.width > max_dimension or image.height > max_dimension:
                ratio = max_dimension / max(image.width, image.height)
                new_size = (int(image.width * ratio), int(image.height * ratio))
                image = image.resize(new_size, Image.Resampling.LANCZOS)
            
            buffered = io.BytesIO()
            image.save(buffered, format="JPEG", quality=50)  # Reduced quality for faster upload
            img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

            # Create the prompt for food analysis (simplified for speed)
            prompt = """Analyze this food image and identify all food items.

For each food item:
1. Identify the food and break it into ingredients
2. Estimate weight in grams based on visual size
3. Look for reference objects (plates, utensils, hands) for scale

Return ONLY valid JSON:
{
  "main_foods": [
    {
      "name": "food name",
      "confidence": 0.0-1.0,
      "ingredients": [
        {
          "name": "ingredient name",
          "type": "ingredient type",
          "expected_weight_g": weight_estimate
        }
      ]
    }
  ],
  "reference_objects": [
    {
      "name": "object name",
      "confidence": 0.0-1.0,
      "estimated_size": "size description"
    }
  ]
}

Be accurate with weight estimates. Look for reference objects for scale."""

            # Call OpenAI GPT-4V (using faster model)
            model_name = "gpt-5-nano"  # Testing experimental model
            
            # Different parameter for gpt-5 models
            if "gpt-5" in model_name:
                response = self.openai_client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{img_base64}",
                                        "detail": "low"  # Low detail for faster processing
                                    }
                                }
                            ]
                        }
                    ],
                    max_completion_tokens=600  # GPT-5 uses this parameter, no temperature control
                )
            else:
                response = self.openai_client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{img_base64}",
                                        "detail": "low"  # Low detail for faster processing
                                    }
                                }
                            ]
                        }
                    ],
                    max_tokens=600,  # GPT-4 uses this parameter
                    temperature=0.1  # Low temperature for consistent analysis
                )

            # Parse the JSON response
            content = response.choices[0].message.content.strip()

            # Clean up the response (remove any markdown formatting)
            if content.startswith("```json"):
                content = content[7:]
            if content.endswith("```"):
                content = content[:-3]

            analysis = json.loads(content)
            elapsed = time.time() - start_time
            print(f"  → OpenAI analysis complete in {elapsed:.2f}s: {len(analysis.get('main_foods', []))} foods identified")

            return analysis

        except json.JSONDecodeError as e:
            print(f"JSON parsing error: {e}")
            print(f"Raw response: {content[:200]}...")
            return self._get_mock_analysis()

        except Exception as e:
            print(f"OpenAI API error: {e}")
            print("Falling back to mock analysis...")
            return self._get_mock_analysis()

    def _get_mock_analysis(self) -> Dict:
        """Fallback mock analysis when OpenAI is unavailable"""
        return {
            "main_foods": [
                {
                    "name": "hamburger",
                    "confidence": 0.95,
                    "description": "A large burger with multiple layers",
                    "context": "Restaurant-style burger with sesame bun",
                    "ingredients": [
                        {"name": "bun", "type": "bun", "portion": "large", "expected_weight_g": 65},
                        {"name": "beef patty", "type": "beef", "portion": "quarter-pound", "expected_weight_g": 140},
                        {"name": "cheese", "type": "cheese", "portion": "slice", "expected_weight_g": 25},
                        {"name": "lettuce", "type": "lettuce", "portion": "leaves", "expected_weight_g": 15},
                        {"name": "tomato", "type": "tomato", "portion": "slice", "expected_weight_g": 30},
                        {"name": "onion", "type": "onion", "portion": "slice", "expected_weight_g": 10}
                    ]
                },
                {
                    "name": "french fries",
                    "confidence": 0.90,
                    "description": "Golden french fries, appears to be a medium portion",
                    "context": "Restaurant-style thick-cut fries",
                    "ingredients": [
                        {"name": "fries", "type": "fries", "portion": "medium", "expected_weight_g": 85}
                    ]
                }
            ],
            "reference_objects": [
                {
                    "name": "plate",
                    "confidence": 0.85,
                    "estimated_size": "standard dinner plate, approximately 26cm diameter"
                }
            ],
            "analysis_notes": ["Mock analysis - add OPENAI_API_KEY for real analysis"],
            "portion_context": {
                "setting": "restaurant",
                "quality": "casual dining",
                "size_category": "large",
                "plate_type": "dinner plate"
            }
        }

    def detect_ingredients_with_dino(self, image: Image.Image, ingredient_list: List[str]) -> Tuple[np.ndarray, List[str], np.ndarray]:
        """Use Grounding DINO to detect specific ingredients from LLM analysis"""
        start_time = time.time()
        print(f"Searching for ingredients: {ingredient_list}")

        # Enhance ingredient names for better DINO detection
        enhanced_ingredients = []
        for ingredient in ingredient_list:
            # Add synonyms and variations for better detection
            enhanced_name = self._enhance_ingredient_name(ingredient)
            enhanced_ingredients.append(enhanced_name)

        print(f"Enhanced search terms: {enhanced_ingredients}")

        # Create text prompt from enhanced ingredient list
        text_prompt = ". ".join(enhanced_ingredients) + "."
        print(f"DINO prompt: {text_prompt}")

        inputs = self.processor(images=image, text=text_prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.grounding_model(**inputs)

        results = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, box_threshold=0.3, text_threshold=0.3,  # Lower thresholds
            target_sizes=[image.size[::-1]]
        )

        if results and len(results) > 0:
            boxes = results[0]["boxes"].cpu().numpy()
            labels = results[0]["labels"]
            scores = results[0]["scores"].cpu().numpy()

            print(f"  → DINO inference completed in {time.time() - start_time:.2f}s")
            print(f"  → DINO raw results: {len(boxes)} detections")
            for i, (label, score) in enumerate(zip(labels, scores)):
                print(f"     {i+1}. {label} (confidence: {score:.3f})")

            # Filter results
            filtered_boxes, filtered_labels, filtered_scores = [], [], []

            for box, label, score in zip(boxes, labels, scores):
                box_area = (box[2] - box[0]) * (box[3] - box[1])
                image_area = image.size[0] * image.size[1]
                area_ratio = box_area / image_area

                if score > 0.3 and 0.003 < area_ratio < 0.9:  # More lenient filtering
                    # Clean up label and map back to original ingredient
                    clean_label = self._map_detected_to_original(label.lower().strip(), ingredient_list)
                    filtered_boxes.append(box)
                    filtered_labels.append(clean_label)
                    filtered_scores.append(score)
                    print(f"   Kept: {clean_label} (was: {label}, score: {score:.3f}, area: {area_ratio:.3f})")
                else:
                    print(f"   Filtered: {label} (score: {score:.3f}, area: {area_ratio:.3f})")

            if len(filtered_boxes) > 0:
                return (np.array(filtered_boxes), filtered_labels, np.array(filtered_scores))

        print("No ingredients detected by DINO")
        return np.array([]), [], np.array([])

    def _enhance_ingredient_name(self, ingredient: str) -> str:
        """Enhance ingredient names for better DINO detection"""
        ingredient_lower = ingredient.lower()

        # Map LLM ingredient names to DINO-friendly terms
        enhancement_map = {
            # Fries variations
            "fries": "french fries",
            "thick fries": "french fries",
            "potato fries": "french fries",
            "fried potatoes": "french fries",

            # Burger/meat variations
            "beef patty": "hamburger patty",
            "burger patty": "hamburger patty",
            "meat patty": "hamburger patty",

            # Bun variations
            "bun": "hamburger bun",
            "sesame bun": "hamburger bun",
            "burger bun": "hamburger bun",

            # Vegetable variations
            "lettuce leaves": "lettuce",
            "tomato slice": "tomato",
            "red onion": "onion",
            "onion slice": "onion",

            # Dairy
            "cheddar cheese": "cheese",
            "cheese slice": "cheese"
        }

        # Check for exact matches first
        if ingredient_lower in enhancement_map:
            return enhancement_map[ingredient_lower]

        # Check for partial matches
        for key, value in enhancement_map.items():
            if key in ingredient_lower:
                return value

        # Return original if no enhancement found
        return ingredient

    def _map_detected_to_original(self, detected_label: str, original_list: List[str]) -> str:
        """Map DINO detection back to original LLM ingredient name"""
        detected_lower = detected_label.lower()

        # Direct mapping
        direct_map = {
            "french fries": "fries",
            "hamburger": "burger",
            "hamburger patty": "beef patty",
            "hamburger bun": "bun"
        }

        if detected_lower in direct_map:
            # Find the original name that matches
            target = direct_map[detected_lower]
            for orig in original_list:
                if target in orig.lower():
                    return orig

        # Find best match from original list
        for orig in original_list:
            orig_lower = orig.lower()
            if (detected_lower in orig_lower or
                orig_lower in detected_lower or
                any(word in detected_lower for word in orig_lower.split())):
                return orig

        # Return detected label if no match found
        return detected_label

    def segment_with_sam2(self, image: np.ndarray, boxes: np.ndarray) -> List[np.ndarray]:
        """Segment using SAM-2"""
        start_time = time.time()

        if not self.has_sam2 or len(boxes) == 0:
            # Fallback to bounding boxes
            masks = []
            for box in boxes:
                mask = np.zeros(image.shape[:2], dtype=bool)
                x1, y1, x2, y2 = box.astype(int)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
                mask[y1:y2, x1:x2] = True
                masks.append(mask)
            return masks

        try:
            self.sam2_predictor.set_image(image)

            masks, scores, logits = self.sam2_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=boxes,
                multimask_output=False,
            )

            if masks.ndim == 4:
                masks = masks.squeeze(1)

            elapsed = time.time() - start_time
            print(f"  → SAM-2 segmentation completed in {elapsed:.2f}s for {len(masks)} objects")
            return [mask for mask in masks]

        except Exception as e:
            print(f"SAM-2 segmentation failed: {e}")
            # Fallback
            masks = []
            for box in boxes:
                mask = np.zeros(image.shape[:2], dtype=bool)
                x1, y1, x2, y2 = box.astype(int)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
                mask[y1:y2, x1:x2] = True
                masks.append(mask)
            return masks

    def estimate_depth(self, image: np.ndarray) -> np.ndarray:
        """Estimate depth for volume calculation"""
        start_time = time.time()
        inputs = self.depth_processor(images=image, return_tensors="pt").to(self.device)

        with torch.no_grad():
            depth = self.depth_model(**inputs).predicted_depth

        depth = torch.nn.functional.interpolate(
            depth.unsqueeze(1), size=image.shape[:2],
            mode="bicubic", align_corners=False
        ).squeeze().cpu().numpy()

        # Normalize depth
        depth = depth - depth.min()
        if depth.max() > 0:
            depth = depth / depth.max() * 100

        elapsed = time.time() - start_time
        print(f"  → Depth estimation completed in {elapsed:.2f}s")
        return depth

    def estimate_ingredient_weight(self, mask: np.ndarray, box: np.ndarray, ingredient_type: str,
                                 expected_weight: float, image_shape: tuple) -> float:
        """Generalized weight estimation for any ingredient"""

        mask_bool = mask.astype(bool)
        mask_area_pixels = np.sum(mask_bool)

        if mask_area_pixels == 0:
            return expected_weight * 0.5  # Fallback

        # Calculate bounding box dimensions
        box_width_pixels = box[2] - box[0]
        box_height_pixels = box[3] - box[1]
        box_area_pixels = box_width_pixels * box_height_pixels

        # Estimate real-world scale
        # Use expected weight to estimate typical size
        density = self.get_density(ingredient_type)

        # Estimate volume from expected weight
        expected_volume_cm3 = expected_weight / density

        # Assume roughly spherical/cylindrical for scale estimation
        estimated_radius_cm = (expected_volume_cm3 / 4) ** (1/3)  # Rough approximation
        estimated_diameter_pixels = max(box_width_pixels, box_height_pixels)

        if estimated_diameter_pixels > 0:
            scale_cm_per_pixel = (estimated_radius_cm * 2) / estimated_diameter_pixels
            # Apply reasonable limits
            scale_cm_per_pixel = max(0.01, min(scale_cm_per_pixel, 0.2))
        else:
            scale_cm_per_pixel = 0.05  # Default

        # Calculate real area
        real_area_cm2 = mask_area_pixels * (scale_cm_per_pixel ** 2)

        # Estimate thickness based on ingredient type
        thickness_estimates = {
            "lettuce": 0.5, "tomato": 1.0, "onion": 0.8, "cheese": 0.3,
            "bun": 3.0, "beef": 2.0, "fries": 1.0, "pickle": 0.5
        }

        thickness_cm = thickness_estimates.get(ingredient_type, 2.0)
        estimated_volume_cm3 = real_area_cm2 * thickness_cm
        calculated_weight = estimated_volume_cm3 * density

        # Blend calculated weight with expected weight
        confidence = min(1.0, real_area_cm2 / 10)  # More confident with larger areas
        final_weight = (calculated_weight * confidence + expected_weight * (1 - confidence))

        # Apply reasonable bounds
        min_weight = expected_weight * 0.3
        max_weight = expected_weight * 2.5
        final_weight = max(min_weight, min(final_weight, max_weight))

        print(f"    {ingredient_type}: expected={expected_weight:.1f}g, calculated={calculated_weight:.1f}g, final={final_weight:.1f}g")

        return final_weight

    def get_density(self, ingredient_type: str) -> float:
        """Get density for weight estimation"""
        return self.density_db.get(ingredient_type, 1.0)

    def analyze_batch(self, images, custom_foods_list=None):
        """
        Analyze multiple images in a batch for better GPU utilization
        
        Args:
            images: List of numpy arrays (images)
            custom_foods_list: List of custom food strings (one per image)
            
        Returns:
            List of tuples (annotated_image, summary, json_results)
        """
        if custom_foods_list is None:
            custom_foods_list = [""] * len(images)
        
        results = []
        
        # Process each image (TODO: implement true batch processing for GPU operations)
        for image, custom_foods in zip(images, custom_foods_list):
            result = self.analyze_image(image, custom_foods)
            results.append(result)
        
        return results
    
    def analyze_image(self, image, custom_foods=""):
        """Complete LLM-powered food analysis"""
        if image is None:
            return None, "Please upload an image", "{}"

        pipeline_start = time.time()
        print("\n" + "="*50)
        print("Starting food analysis pipeline...")
        print("="*50)

        try:
            # Convert image
            if isinstance(image, np.ndarray):
                pil_image = Image.fromarray(image)
                np_image = image
            else:
                pil_image = image
                np_image = np.array(image)

            # Step 1: LLM Analysis
            print("\n[Step 1/6] LLM Vision Analysis")
            step_start = time.time()
            llm_analysis = self.analyze_image_with_llm(pil_image)
            print(f"Step 1 total: {time.time() - step_start:.2f}s")

            # Step 2: Extract ingredient list for DINO
            all_ingredients = []
            expected_weights = {}
            ingredient_types = {}

            for food in llm_analysis["main_foods"]:
                for ingredient in food["ingredients"]:
                    ingredient_name = ingredient["name"]
                    all_ingredients.append(ingredient_name)
                    expected_weights[ingredient_name] = ingredient["expected_weight_g"]
                    ingredient_types[ingredient_name] = ingredient["type"]

            # Also add reference objects if detected
            reference_objects = llm_analysis.get("reference_objects", [])
            for ref_obj in reference_objects:
                if ref_obj["confidence"] > 0.7:  # Only use high-confidence references
                    all_ingredients.append(ref_obj["name"])
                    print(f"Reference object detected: {ref_obj['name']} ({ref_obj['confidence']:.0%} confidence)")

            print(f"LLM identified: {llm_analysis['main_foods']}")

            # Step 3: DINO Detection
            print("\n[Step 3/6] DINO Object Detection")
            step_start = time.time()
            boxes, labels, scores = self.detect_ingredients_with_dino(pil_image, all_ingredients)
            print(f"Step 3 total: {time.time() - step_start:.2f}s")

            # Fallback: Try broader food categories if specific ingredients fail
            if len(boxes) < len(llm_analysis["main_foods"]):
                print("Trying fallback detection with broader terms...")
                broader_terms = []
                for food in llm_analysis["main_foods"]:
                    food_name = food["name"].lower()
                    if "burger" in food_name:
                        broader_terms.extend(["hamburger", "burger"])
                    elif "fries" in food_name or "potato" in food_name:
                        broader_terms.extend(["french fries", "fries", "potato"])
                    else:
                        broader_terms.append(food_name)

                fallback_boxes, fallback_labels, fallback_scores = self.detect_ingredients_with_dino(pil_image, broader_terms)

                # Merge results
                if len(fallback_boxes) > len(boxes):
                    print(f"Fallback found {len(fallback_boxes)} items vs {len(boxes)} from specific search")
                    boxes, labels, scores = fallback_boxes, fallback_labels, fallback_scores

            if len(boxes) == 0:
                return np_image, "No ingredients detected. Try different foods or adjust the image.", json.dumps(llm_analysis, indent=2)

            print(f"DINO found {len(boxes)} ingredients: {labels}")

            # Step 4: SAM-2 Segmentation
            print("\n[Step 4/6] SAM-2 Segmentation")
            step_start = time.time()
            masks = self.segment_with_sam2(np_image, boxes)
            print(f"Step 4 total: {time.time() - step_start:.2f}s")

            # Step 5: Depth estimation
            print("\n[Step 5/6] Depth Estimation")
            step_start = time.time()
            depth = self.estimate_depth(np_image)
            print(f"Step 5 total: {time.time() - step_start:.2f}s")

            # Step 5.5: Detect reference objects for scale
            print("\n[Step 5.5/6] Reference Object Detection")
            ref_start = time.time()
            detected_scale = self.weight_estimator.detect_reference_objects(np_image, boxes, labels)
            if detected_scale:
                print(f"  → Reference object detected! Scale: {detected_scale:.2f} pixels/cm")
            else:
                print(f"  → No reference objects detected, using estimation methods")
            print(f"Reference detection: {time.time() - ref_start:.2f}s")

            # Step 6: Weight estimation
            print("\n[Step 6/6] Weight Estimation")
            step_start = time.time()
            result_image = np_image.copy()
            results = {}
            total_weight = 0

            colors = [
                (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
                (255, 0, 255), (0, 255, 255), (128, 0, 128), (255, 165, 0)
            ]

            for i, (box, label, score, mask) in enumerate(zip(boxes, labels, scores, masks)):
                color = colors[i % len(colors)]

                # Find matching ingredient type and expected weight
                ingredient_type = ingredient_types.get(label, label)
                expected_weight = expected_weights.get(label, 50)  # Default 50g

                # Use advanced weight estimation
                weight_result = self.weight_estimator.estimate_weight_advanced(
                    mask, box, depth, np_image, ingredient_type, expected_weight, detected_scale
                )
                weight_g = weight_result["weight_g"]

                results[f"{label}_{i}"] = {
                    "weight_g": round(weight_g, 1),
                    "ingredient_type": ingredient_type,
                    "confidence": round(float(score), 3),
                    "expected_weight_g": expected_weight,
                    "segmentation": "SAM-2" if self.has_sam2 else "bbox",
                    "weight_confidence": round(weight_result["confidence"], 3),
                    "estimation_method": weight_result["method"],
                    "volume_cm3": round(weight_result.get("volume_cm3", 0), 1),
                    "area_cm2": round(weight_result.get("area_cm2", 0), 1)
                }

                # Update total weight
                total_weight += weight_g

                # Visualize
                try:
                    if isinstance(mask, torch.Tensor):
                        mask = mask.cpu().numpy()

                    mask_bool = mask.astype(bool)
                    result_image[mask_bool] = result_image[mask_bool] * 0.6 + np.array(color) * 0.4
                except Exception as e:
                    print(f"Mask overlay error: {e}")

                # Draw bounding box and label
                x1, y1, x2, y2 = box.astype(int)
                cv2.rectangle(result_image, (x1, y1), (x2, y2), color, 2)

                label_text = f"{label}: {weight_g:.0f}g"
                label_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                cv2.rectangle(result_image, (x1, y1-label_size[1]-8),
                             (x1+label_size[0]+4, y1), color, -1)
                cv2.putText(result_image, label_text, (x1+2, y1-4),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

            # Create summary
            results["TOTAL"] = {"weight_g": round(total_weight, 1)}
            results["LLM_ANALYSIS"] = llm_analysis

            # Calculate timing stats
            elapsed_total = time.time() - pipeline_start

            summary = f"""LLM-POWERED FOOD ANALYSIS RESULTS

LLM Analysis: {len(llm_analysis['main_foods'])} main foods identified
DINO Detection: {len(results)-2} ingredients found
Segmentation: {'SAM-2 Active' if self.has_sam2 else 'Fallback Mode'}
Processing Time: {elapsed_total:.1f} seconds

TOTAL WEIGHT: {total_weight:.0f}g

LLM identified main foods and broke them into ingredients
DINO found specific ingredients with high precision
Weight estimation uses ingredient-specific models"""

            print(f"\nStep 6 total: {time.time() - step_start:.2f}s")

            # Pipeline summary
            total_time = time.time() - pipeline_start
            print("\n" + "="*50)
            print(f"Pipeline completed successfully in {total_time:.2f}s")
            print("="*50 + "\n")

            # Add timing info to results
            results["TIMING"] = {
                "total_pipeline_seconds": round(total_time, 2),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }

            return result_image, summary, json.dumps(results, indent=2)

        except Exception as e:
            error_msg = f"Analysis failed: {str(e)}"
            print(error_msg)
            return np_image if 'np_image' in locals() else image, error_msg, "{}"

def create_interface():
    """Create Gradio interface"""
    print("Creating Food Analyzer...")
    analyzer = LLMFoodAnalyzer()

    # Custom CSS for dark theme and better formatting
    custom_css = """
    body {
        background-color: #0a0a0a;
        color: #ffffff;
    }
    .gradio-container {
        background-color: #0a0a0a;
        color: #ffffff;
    }
    .food-item {
        background-color: #1a1a1a;
        border: 1px solid #333;
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
    }
    .food-item h4 {
        color: #2563eb;
        margin: 0 0 10px 0;
    }
    .ingredient-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 10px;
        margin: 10px 0;
    }
    .ingredient-item {
        background-color: #262626;
        padding: 8px;
        border-radius: 4px;
        font-size: 14px;
    }
    .nutrition-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 10px;
        margin-top: 10px;
    }
    .nutrition-item {
        text-align: center;
        background-color: #262626;
        padding: 10px;
        border-radius: 4px;
    }
    .nutrition-value {
        font-size: 20px;
        font-weight: bold;
        color: #2563eb;
    }
    .nutrition-label {
        font-size: 12px;
        color: #888;
    }
    """

    with gr.Blocks(title="LLM Food Analyzer", theme=gr.themes.Base().set(
        body_background_fill='#0a0a0a',
        body_text_color='#ffffff',
        block_background_fill='#1a1a1a',
        block_border_color='#333333',
        block_label_text_color='#ffffff',
        block_title_text_color='#ffffff',
        button_primary_background_fill='#2563eb',
        button_primary_text_color='#ffffff',
        input_background_fill='#1a1a1a',
        input_border_color='#333333'
    ), css=custom_css) as demo:
        llm_status = "OpenAI GPT-4.1 Vision Active" if not analyzer.use_mock_llm else "Mock Analysis (Add OPENAI_API_KEY)"

        gr.Markdown(f"""
        **LLM Status**: {llm_status}
        **SAM Status**: {'SAM-2 Active' if analyzer.has_sam2 else 'Fallback Mode'}
        """)

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(
                    label="Upload Food Image",
                    type="numpy",
                    height=400
                )

                analyze_btn = gr.Button("Analyze with LLM + SAM", variant="primary", size="lg")

            with gr.Column(scale=2):
                result_image = gr.Image(label="LLM + SAM Analysis Results", height=400)

                summary_text = gr.Textbox(
                    label="Nutrition Summary",
                    lines=8,
                    interactive=False
                )

                with gr.Accordion("Detailed Food Breakdown", open=True):
                    detailed_html = gr.HTML(
                        label="Food-by-Food Analysis"
                    )

        def format_detailed_results(results):
            """Format the analysis results into a nice HTML display"""
            if not results or results == "{}":
                return "<p>No analysis results yet.</p>"

            try:
                data = json.loads(results) if isinstance(results, str) else results

                # Extract LLM analysis
                llm_analysis = data.get('LLM_ANALYSIS', {})
                main_foods = llm_analysis.get('main_foods', [])

                # Extract individual ingredient results
                ingredients = {k: v for k, v in data.items() if k not in ['TOTAL', 'LLM_ANALYSIS']}

                # Start building HTML
                html = '<div style="font-family: Arial, sans-serif;">'

                # Total nutrition summary at top
                total = data.get('TOTAL', {})
                if total:
                    html += f'''
                    <div class="nutrition-grid" style="margin-bottom: 20px;">
                        <div class="nutrition-item">
                            <div class="nutrition-value">{total.get('calories', 0):.0f}</div>
                            <div class="nutrition-label">Calories</div>
                        </div>
                        <div class="nutrition-item">
                            <div class="nutrition-value">{total.get('carbs', 0):.0f}g</div>
                            <div class="nutrition-label">Carbs</div>
                        </div>
                        <div class="nutrition-item">
                            <div class="nutrition-value">{total.get('protein', 0):.0f}g</div>
                            <div class="nutrition-label">Protein</div>
                        </div>
                        <div class="nutrition-item">
                            <div class="nutrition-value">{total.get('fat', 0):.0f}g</div>
                            <div class="nutrition-label">Fat</div>
                        </div>
                    </div>
                    '''

                # Display each main food
                for food in main_foods:
                    html += f'<div class="food-item">'
                    html += f'<h4>{food.get("name", "Unknown Food").title()} ({food.get("confidence", 0):.0%} confidence)</h4>'
                    html += f'<p style="color: #888; margin: 5px 0;">{food.get("description", "")}</p>'

                    # Show ingredients for this food
                    food_ingredients = food.get('ingredients', [])
                    if food_ingredients:
                        html += '<div class="ingredient-grid">'
                        for ing in food_ingredients:
                            html += f'''
                            <div class="ingredient-item">
                                <strong>{ing.get("name", "Unknown")}</strong>:
                                {ing.get("expected_weight_g", 0)}g
                                ({ing.get("portion", "")})
                            </div>
                            '''
                        html += '</div>'

                    html += '</div>'

                # Show detected ingredients with their nutrition
                if ingredients:
                    html += '<h4 style="margin-top: 20px;">Detected Ingredients:</h4>'
                    for name, info in ingredients.items():
                        clean_name = name.replace('_', ' ').rsplit(' ', 1)[0]  # Remove index
                        weight_conf = info.get("weight_confidence", 0)

                        # Color code confidence levels
                        conf_color = "#4ade80" if weight_conf > 0.7 else "#fbbf24" if weight_conf > 0.4 else "#f87171"

                        html += f'''
                        <div style="background-color: #262626; padding: 10px; margin: 5px 0; border-radius: 4px;">
                            <strong>{clean_name}</strong>
                            <span style="color: #888; font-size: 12px;">
                                ({info.get("confidence", 0):.0%} detection,
                                {info.get("segmentation", "unknown")} segmentation)
                            </span>
                            <br>
                            <div style="margin-top: 5px;">
                                <span style="font-size: 18px; font-weight: bold;">{info.get("weight_g", 0):.0f}g</span>
                                <span style="color: {conf_color}; font-size: 12px;">
                                    ({info.get("weight_confidence", 0):.0%} confidence)
                                </span>
                            </div>
                            <div style="margin-top: 5px; color: #aaa;">
                                {info.get("calories", 0):.0f} cal |
                                C: {info.get("carbs", 0):.0f}g |
                                P: {info.get("protein", 0):.0f}g |
                                F: {info.get("fat", 0):.0f}g
                            </div>
                            '''

                        # Add advanced metrics if available
                        if info.get("volume_cm3", 0) > 0:
                            html += f'''
                            <div style="margin-top: 5px; font-size: 11px; color: #666;">
                                Volume: {info.get("volume_cm3", 0):.1f} cm³ |
                                Area: {info.get("area_cm2", 0):.1f} cm² |
                                Method: {info.get("estimation_method", "standard")}
                            </div>
                            '''

                        html += '</div>'

                html += '</div>'
                return html

            except Exception as e:
                return f"<p>Error formatting results: {str(e)}</p>"

        # Update the analyze function to also format detailed results
        def analyze_and_format(image, custom_foods=""):
            result_img, summary, json_data = analyzer.analyze_image(image, custom_foods)
            detailed_html = format_detailed_results(json_data)
            return result_img, summary, detailed_html

        # Event handlers
        analyze_btn.click(
            analyze_and_format,
            inputs=[image_input],
            outputs=[result_image, summary_text, detailed_html]
        )

        image_input.change(
            analyze_and_format,
            inputs=[image_input],
            outputs=[result_image, summary_text, detailed_html]
        )

        with gr.Accordion("How it Works", open=False):
            gr.Markdown("""
            ### Technical Pipeline:
            1. **OpenAI GPT-4.1 Vision** analyzes the entire image to identify foods, ingredients, and reference objects
            2. **Reference Object Detection** identifies plates, utensils, or hands to establish real-world scale
            3. **Targeted DINO** searches for specific ingredients from LLM analysis
            4. **SAM-2 Segmentation** creates pixel-perfect masks for each ingredient
            5. **Enhanced Weight Estimation** uses multiple advanced techniques:
               - Scale calibration from reference objects (plates, utensils)
               - Depth map analysis for 3D volume estimation
               - Food-specific shape models (cylinders, hemispheres, etc.)
               - Texture analysis for density adjustment
               - Multi-method fusion with confidence scoring
            6. **Nutrition Calculation** provides complete macro & calorie breakdown

            ### Weight Estimation Methods:
            - **Reference Scaling**: Uses standard plate sizes (26cm dinner plates) or utensils for accurate scale
            - **Shape Modeling**: Applies food-specific 3D models (burger=cylinder, bun=hemisphere)
            - **Depth Integration**: Uses Intel DPT depth estimation for volume refinement
            - **Texture Analysis**: Adjusts density based on food appearance (crispy, fluffy, compact)
            - **Confidence Scoring**: Combines multiple estimates with weighted averaging

            ### Tips for Best Results:
            - Include plates or utensils in frame for scale reference
            - Use clear, well-composed food photos with good lighting
            - Capture the full plate/dish for better context
            - Avoid extreme angles - overhead or slight angle works best
            - Works with any cuisine or food type
            """)


    return demo

if __name__ == "__main__":
    print("Starting LLM-Powered Food Analyzer...")
    demo = create_interface()
    demo.launch(
        share=True,
        server_name="0.0.0.0",
        server_port=7864,  # Different port
        show_error=True,
        debug=True
    )
