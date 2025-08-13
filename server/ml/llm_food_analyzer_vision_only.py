#!/usr/bin/env python3
"""
Vision-only Food Analyzer
Focuses on detection, segmentation, and weight estimation without nutrition calculations
"""

import os
import sys
import json
import numpy as np
from PIL import Image
import cv2
import torch
from typing import List, Dict, Tuple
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

# Import from parent directory
import sys
import os
parent_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, parent_dir)
from enhanced_weight_estimation import EnhancedWeightEstimator

class LLMFoodAnalyzer:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")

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

        # Initialize enhanced weight estimator without nutrition database
        self.weight_estimator = EnhancedWeightEstimator({})

    def _load_models(self):
        """Load models using the working demo pattern"""
        try:
            # Load Grounding DINO
            print("Loading Grounding DINO...")
            self.processor = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
            self.grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny").to(self.device)

            # Load depth estimator
            print("Loading depth estimator...")
            self.depth_processor = AutoImageProcessor.from_pretrained("Intel/dpt-large")
            self.depth_model = AutoModelForDepthEstimation.from_pretrained("Intel/dpt-large").to(self.device)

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
            print(f"SAM-2 loading failed, using fallback: {e}")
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
            print("Using mock LLM response")
            return self._get_mock_llm_response()

        # Convert image to base64
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode()

        try:
            # Create prompt
            prompt = """Analyze this food image and provide a detailed breakdown.

For each main food item you see, provide:
1. Name of the food
2. Confidence level (0-1)
3. Brief description
4. List of visible ingredients with expected weight ranges

Also identify any reference objects (plates, utensils, etc.) for scale.

Format as JSON:
{
    "main_foods": [
        {
            "name": "burger",
            "confidence": 0.95,
            "description": "Classic hamburger with multiple layers",
            "ingredients": [
                {"name": "bun", "expected_weight_g": 60},
                {"name": "beef patty", "expected_weight_g": 120},
                {"name": "lettuce", "expected_weight_g": 20},
                {"name": "tomato", "expected_weight_g": 30},
                {"name": "cheese", "expected_weight_g": 20}
            ]
        }
    ],
    "reference_objects": [
        {
            "name": "dinner plate",
            "confidence": 0.9,
            "estimated_size": "standard 10-inch diameter"
        }
    ]
}"""

            # Call OpenAI GPT-4V
            response = self.openai_client.chat.completions.create(
                model="gpt-4o",  # Using GPT-4o with vision capabilities
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{img_base64}"
                                }
                            }
                        ]
                    }
                ],
                temperature=0.3,
                max_tokens=1000
            )

            # Parse response
            llm_output = response.choices[0].message.content
            print(f"LLM Response received in {time.time() - start_time:.2f}s")

            # Extract JSON from response
            try:
                # Find JSON in response
                import re
                json_match = re.search(r'\{.*\}', llm_output, re.DOTALL)
                if json_match:
                    analysis = json.loads(json_match.group())
                else:
                    raise ValueError("No JSON found in response")
            except:
                print("Failed to parse LLM response as JSON, using fallback")
                analysis = self._get_mock_llm_response()

            print(f"LLM analysis completed in {time.time() - start_time:.2f}s")
            return analysis

        except Exception as e:
            print(f"LLM analysis failed: {e}")
            return self._get_mock_llm_response()

    def _get_mock_llm_response(self) -> Dict:
        """Fallback response when LLM is not available"""
        return {
            "main_foods": [
                {
                    "name": "burger",
                    "confidence": 0.95,
                    "description": "Classic hamburger with multiple layers",
                    "ingredients": [
                        {"name": "bun", "expected_weight_g": 60},
                        {"name": "beef patty", "expected_weight_g": 120},
                        {"name": "lettuce", "expected_weight_g": 20},
                        {"name": "tomato", "expected_weight_g": 30},
                        {"name": "cheese", "expected_weight_g": 20},
                        {"name": "onion", "expected_weight_g": 10}
                    ]
                },
                {
                    "name": "french fries",
                    "confidence": 0.90,
                    "description": "Golden french fries, appears to be a medium portion",
                    "ingredients": [
                        {"name": "fries", "expected_weight_g": 150}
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

            # Specific vegetables
            "lettuce": "lettuce leaf",
            "tomato": "tomato slice",
            "onion": "onion slices",
            "pickle": "pickle slices",

            # Cheese
            "cheese": "cheese slice",
            "cheddar": "cheese slice",

            # Sauces (hard to detect individually)
            "sauce": "condiment",
            "ketchup": "condiment",
            "mayo": "condiment",
            "mayonnaise": "condiment",
            "mustard": "condiment"
        }

        # Look for matches
        for key, value in enhancement_map.items():
            if key in ingredient_lower:
                return value

        # If no enhancement found, return original
        return ingredient

    def _map_detected_to_original(self, detected_label: str, ingredient_list: List[str]) -> str:
        """Map detected label back to original ingredient name"""
        detected_lower = detected_label.lower()

        # Check for direct matches first
        for orig in ingredient_list:
            if orig.lower() in detected_lower or detected_lower in orig.lower():
                return orig

        # Check for known mappings
        mapping = {
            "french fries": "fries",
            "hamburger bun": "bun",
            "hamburger patty": "beef patty",
            "lettuce leaf": "lettuce",
            "tomato slice": "tomato",
            "onion slices": "onion",
            "cheese slice": "cheese",
            "condiment": "sauce"
        }

        for detected, orig in mapping.items():
            if detected in detected_lower:
                # Find the original ingredient that matches
                for ingredient in ingredient_list:
                    if orig in ingredient.lower():
                        return ingredient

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
        """Estimate depth map for weight estimation"""
        start_time = time.time()
        # Convert to PIL
        pil_image = Image.fromarray(image)

        # Process
        inputs = self.depth_processor(images=pil_image, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.depth_model(**inputs)
            predicted_depth = outputs.predicted_depth

        # Interpolate to original size
        prediction = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=image.shape[:2],
            mode="bicubic",
            align_corners=False,
        )

        # Normalize depth
        depth_map = prediction.squeeze().cpu().numpy()
        depth_map = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())

        print(f"  → Depth estimation completed in {time.time() - start_time:.2f}s")
        return depth_map

    def analyze_image(self, image, custom_foods=""):
        """Complete vision-only food analysis"""
        if image is None:
            return None, "Please upload an image", "{}"

        pipeline_start = time.time()
        print("\n" + "="*50)
        print("Starting food analysis pipeline...")
        print("="*50)

        try:
            # Convert to standard format
            if isinstance(image, np.ndarray):
                pil_image = Image.fromarray(image)
                np_image = image
            else:
                pil_image = image
                np_image = np.array(pil_image)

            # Step 1: LLM Analysis
            print("\n[Step 1/6] LLM Food Analysis")
            step_start = time.time()
            llm_analysis = self.analyze_image_with_llm(pil_image)
            print(f"Step 1 total: {time.time() - step_start:.2f}s")

            # Extract all ingredients
            all_ingredients = []
            expected_weights = {}
            ingredient_types = {}

            for food in llm_analysis["main_foods"]:
                food_name = food["name"]
                for ingredient in food.get("ingredients", []):
                    ingredient_name = ingredient["name"]
                    all_ingredients.append(ingredient_name)
                    expected_weights[ingredient_name] = ingredient.get("expected_weight_g", 50)
                    ingredient_types[ingredient_name] = ingredient_name  # Simplified

            # Step 2: Detect reference objects (optional)
            if llm_analysis.get("reference_objects"):
                print("\n[Step 2/6] Reference Object Detection")
                for ref_obj in llm_analysis["reference_objects"]:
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
                    "name": label,
                    "weight_g": round(weight_g, 1),
                    "ingredient_type": ingredient_type,
                    "confidence": round(float(score), 3),
                    "expected_weight_g": expected_weight,
                    "segmentation": "SAM-2" if self.has_sam2 else "bbox",
                    "weight_confidence": round(weight_result["confidence"], 3),
                    "estimation_method": weight_result["method"],
                    "volume_cm3": round(weight_result.get("volume_cm3", 0), 1),
                    "area_cm2": round(weight_result.get("area_cm2", 0), 1),
                    "bbox": box.tolist()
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
            results["TOTAL_WEIGHT"] = round(total_weight, 1)
            results["LLM_ANALYSIS"] = llm_analysis

            # Calculate timing stats
            elapsed_total = time.time() - pipeline_start

            summary = f"""VISION-ONLY FOOD ANALYSIS RESULTS

LLM Analysis: {len(llm_analysis['main_foods'])} main foods identified
DINO Detection: {len(results)-2} ingredients found
Segmentation: {'SAM-2 Active' if self.has_sam2 else 'Fallback Mode'}
Processing Time: {elapsed_total:.1f} seconds

TOTAL WEIGHT: {total_weight:.0f}g

Detected Items:
"""
            for key, value in results.items():
                if key not in ["TOTAL_WEIGHT", "LLM_ANALYSIS"]:
                    summary += f"- {value['name']}: {value['weight_g']}g (confidence: {value['confidence']:.1%})\n"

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