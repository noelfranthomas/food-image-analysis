#!/usr/bin/env python3
"""
Improved Food Detector with Better DINO Integration
Uses DINO for direct food detection when LLM is not available
"""

import torch
import numpy as np
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

class ImprovedFoodDetector:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Load Grounding DINO
        print("Loading Grounding DINO...")
        self.processor = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            "IDEA-Research/grounding-dino-tiny"
        ).to(self.device)
        
        # Common food terms that DINO recognizes well
        self.food_vocabulary = [
            # Main dishes
            "food", "meal", "dish", "plate",
            "burger", "hamburger", "sandwich", "pizza", "pasta", "salad",
            "chicken", "beef", "fish", "meat", "steak",
            
            # Ingredients
            "bread", "bun", "cheese", "lettuce", "tomato", "onion",
            "sauce", "vegetables", "greens",
            
            # Sides
            "fries", "french fries", "potato", "rice", "beans",
            
            # Drinks and desserts
            "drink", "beverage", "dessert", "cake", "ice cream",
            
            # General items
            "bowl", "container", "cup"
        ]
    
    def detect_all_food_items(self, image: Image.Image):
        """Detect all visible food items using DINO"""
        # Use a general prompt that covers many food types
        text_prompt = ". ".join(self.food_vocabulary) + "."
        
        inputs = self.processor(images=image, text=text_prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Post-process with lower thresholds for better detection
        results = self.processor.post_process_grounded_object_detection(
            outputs, 
            inputs.input_ids, 
            box_threshold=0.2,  # Lower threshold
            text_threshold=0.25,  # Lower threshold
            target_sizes=[image.size[::-1]]
        )
        
        if results and len(results) > 0:
            return results[0]
        return None
    
    def detect_specific_items(self, image: Image.Image, items: list):
        """Detect specific food items"""
        # Create targeted prompt
        text_prompt = ". ".join(items) + "."
        
        inputs = self.processor(images=image, text=text_prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        results = self.processor.post_process_grounded_object_detection(
            outputs, 
            inputs.input_ids, 
            box_threshold=0.25,
            text_threshold=0.25,
            target_sizes=[image.size[::-1]]
        )
        
        if results and len(results) > 0:
            return results[0]
        return None
    
    def improve_detection_prompts(self, base_terms):
        """Enhance detection terms for better DINO performance"""
        enhanced_terms = []
        
        # Mapping for better detection
        enhancements = {
            "burger": ["hamburger", "burger", "beef patty"],
            "fries": ["french fries", "fries", "potato fries"],
            "pizza": ["pizza", "pizza slice"],
            "pasta": ["pasta", "spaghetti", "noodles"],
            "salad": ["salad", "greens", "vegetables"],
            "sandwich": ["sandwich", "bread"],
            "chicken": ["chicken", "poultry", "meat"],
            "drink": ["drink", "beverage", "cup", "glass"]
        }
        
        for term in base_terms:
            term_lower = term.lower()
            
            # Check if we have enhancements
            for key, values in enhancements.items():
                if key in term_lower:
                    enhanced_terms.extend(values)
                    break
            else:
                # No enhancement found, use original
                enhanced_terms.append(term)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_terms = []
        for term in enhanced_terms:
            if term.lower() not in seen:
                seen.add(term.lower())
                unique_terms.append(term)
        
        return unique_terms

# Example usage
if __name__ == "__main__":
    detector = ImprovedFoodDetector()
    
    # Test with an image
    test_image = Image.new('RGB', (640, 480), color='white')
    
    print("\nDetecting all food items...")
    results = detector.detect_all_food_items(test_image)
    if results:
        print(f"Found {len(results['boxes'])} items")
        for label, score in zip(results['labels'], results['scores']):
            print(f"- {label}: {score:.2f}")
    
    print("\nDetecting specific items...")
    specific_results = detector.detect_specific_items(test_image, ["burger", "fries", "drink"])
    if specific_results:
        print(f"Found {len(specific_results['boxes'])} specific items")