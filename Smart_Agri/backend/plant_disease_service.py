"""
Plant Leaf Disease Detection Service
=====================================
Production-ready service for plant disease classification using trained CNN model.

Features:
- Dynamic class extraction from dataset folder structure
- Efficient model loading at startup
- Image preprocessing matching training pipeline
- Top-K predictions with confidence scores
- Professional error handling
"""

import io
import os
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from PIL import Image, ImageOps, UnidentifiedImageError
from fastapi.concurrency import run_in_threadpool
from plant_village_onnx import PlantVillageModel, LABELS, CACHE
from fastapi import APIRouter, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import logging
import traceback

# LAZY LOAD: TensorFlow only when needed
# Import happens inside load_plant_disease_model() function
# This prevents hanging during module import on Render

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model/plant_disease_prediction_model.h5"
CLASS_NAMES_PATH = BASE_DIR / "model/plant_disease_class_names.txt"
DATASET_PATH = BASE_DIR / "data/plant-village dataset/plantvillage dataset/color"
IMAGE_SIZE = (224, 224)  # Standard ResNet/VGG input size
TOP_K_PREDICTIONS = 3

# ============================================================================
# GLOBAL MODEL AND CLASS MAPPING
# ============================================================================

plant_disease_model = None  # Loaded lazily on first use
class_names: List[str] = []
class_mapping: Dict[int, str] = {}

# ============================================================================
# DATASET CLASS EXTRACTION
# ============================================================================

def extract_class_names_from_dataset(dataset_path: str) -> List[str]:
    """
    Dynamically extract class names from dataset folder structure.
    
    Args:
        dataset_path: Path to dataset directory containing class folders
        
    Returns:
        Sorted list of class names (folder names)
        
    Raises:
        FileNotFoundError: If dataset path doesn't exist
        ValueError: If no valid class folders found
    """
    dataset_dir = Path(dataset_path)
    
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_path}")
    
    # Get all subdirectories (each represents a disease class)
    class_folders = [
        d.name for d in dataset_dir.iterdir() 
        if d.is_dir() and not d.name.startswith('.')
    ]
    
    if not class_folders:
        raise ValueError(f"No class folders found in: {dataset_path}")
    
    # Sort alphabetically to match model training order
    class_folders.sort()
    
    logger.info(f"Extracted {len(class_folders)} disease classes from dataset")
    logger.info(f"   Classes: {', '.join(class_folders[:5])}{'...' if len(class_folders) > 5 else ''}")
    
    return class_folders


def create_class_mapping(class_names: List[str]) -> Dict[int, str]:
    """
    Create mapping from class index to class name.
    
    Args:
        class_names: List of class names in order
        
    Returns:
        Dictionary mapping index to class name
    """
    return {idx: name for idx, name in enumerate(class_names)}


# ============================================================================
# MODEL LOADING
# ============================================================================

def load_plant_disease_model(model_path: str):
    """
    Load trained plant disease detection model.
    
    Args:
        model_path: Path to .h5 model file
        
    Returns:
        Loaded Keras model
        
    Raises:
        FileNotFoundError: If model file doesn't exist
        Exception: If model loading fails
    """
    # LAZY LOAD: Import TensorFlow only when needed (not at module level)
    from tensorflow import keras
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    try:
        logger.info(f"Loading plant disease model from: {model_path}")
        model = keras.models.load_model(model_path, compile=False)
        
        # Get model info
        input_shape = model.input_shape
        output_shape = model.output_shape
        
        logger.info(f"Model loaded successfully!")
        logger.info(f"   Input shape: {input_shape}")
        logger.info(f"   Output shape: {output_shape}")
        logger.info(f"   Total classes: {output_shape[-1]}")
        
        return model
        
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise


# ============================================================================
# IMAGE PREPROCESSING
# ============================================================================

def preprocess_image(image: Image.Image, target_size: Tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """
    Preprocess image to match model training pipeline.
    
    Critical: This must match the preprocessing used during model training!
    
    Args:
        image: PIL Image object
        target_size: Target dimensions (height, width)
        
    Returns:
        Preprocessed image array ready for model prediction
    """
    # Convert to RGB (handles grayscale, RGBA, etc.)
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Resize to model input size
    image = image.resize(target_size, Image.Resampling.BILINEAR)
    
    # Convert to numpy array
    img_array = np.array(image, dtype=np.float32)
    
    # Normalize to [0, 1] range (most common for ImageDataGenerator)
    img_array = img_array / 255.0
    
    # Add batch dimension: (height, width, channels) -> (1, height, width, channels)
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array


# ============================================================================
# NAME CLEANING UTILITIES
# ============================================================================

def clean_crop_name(raw_crop: str) -> str:
    """
    Clean and normalize crop name for display.
    
    Examples:
        "Cherry_(including_sour)" → "Cherry (Including Sour)"
        "Corn_(maize)" → "Corn (Maize)"
        "Pepper,_bell" → "Pepper, Bell"
    
    Args:
        raw_crop: Raw crop name from dataset
        
    Returns:
        Cleaned, human-readable crop name
    """
    # Replace underscores with spaces
    clean = raw_crop.replace('_', ' ')
    
    # Apply title case
    clean = clean.title()
    
    return clean


def clean_disease_name(raw_disease: str) -> str:
    """
    Clean and normalize disease name for display.
    
    Examples:
        "Powdery_mildew" → "Powdery Mildew"
        "Late_blight" → "Late Blight"
        "healthy" → "Healthy"
    
    Args:
        raw_disease: Raw disease name from dataset
        
    Returns:
        Cleaned, human-readable disease name
    """
    # Replace underscores with spaces
    clean = raw_disease.replace('_', ' ')
    
    # Apply title case
    clean = clean.title()
    
    return clean


# ============================================================================
# PREDICTION LOGIC
# ============================================================================

def predict_disease(
    predictions: np.ndarray,
    class_mapping: Dict[int, str],
    top_k: int = TOP_K_PREDICTIONS
) -> Dict:
    """Convert class probabilities to the response shared by both models."""
    if (predictions.shape != (len(class_mapping),) or not np.isfinite(predictions).all()
            or predictions.min() < 0 or not np.isclose(predictions.sum(), 1, atol=1e-3)):
        raise ValueError("Invalid leaf model probabilities")

    # Get top K predictions
    top_indices = np.argsort(predictions)[-top_k:][::-1]  # Descending order
    
    # Format top predictions
    top_predictions = [
        {
            "class": class_mapping[int(idx)],
            "confidence": float(predictions[idx])
        }
        for idx in top_indices
    ]
    
    # Get primary prediction
    primary_idx = top_indices[0]
    primary_class = class_mapping[int(primary_idx)]
    primary_confidence = float(predictions[primary_idx])
    
    # Extract raw plant and disease names (everything before/after '___')
    if '___' in primary_class:
        raw_plant = primary_class.split('___')[0]
        raw_disease = primary_class.split('___')[1]
    else:
        raw_plant = "Unknown"
        raw_disease = primary_class
    
    # Clean names for user-friendly display
    clean_plant = clean_crop_name(raw_plant)
    clean_disease = clean_disease_name(raw_disease)
    
    # A classification probability does not measure tissue damage.
    severity = "Healthy" if raw_disease.lower() == "healthy" else "Unknown"

    # Add warning for low confidence predictions
    warning = None
    if primary_confidence < 0.70:
        warning = "Low confidence prediction. Consider uploading a clearer image or different angle."
    
    # Format top 3 predictions with cleaned names
    top_3_formatted = []
    for pred in top_predictions[:3]:
        pred_class = pred["class"]
        if '___' in pred_class:
            pred_plant = pred_class.split('___')[0]
            pred_disease = pred_class.split('___')[1]
        else:
            pred_plant = "Unknown"
            pred_disease = pred_class
        
        top_3_formatted.append({
            "crop": clean_crop_name(pred_plant),
            "disease": clean_disease_name(pred_disease),
            "confidence": pred["confidence"]
        })
    
    return {
        "crop": clean_plant,
        "disease": clean_disease,
        "raw_crop": raw_plant,  # Raw crop name from model (preserve original case)
        "raw_disease": raw_disease,  # Raw disease name from model (preserve original case)
        "confidence": primary_confidence,
        "severity": severity,
        "warning": warning,
        "top_3": top_3_formatted
    }


# ============================================================================
# FASTAPI ROUTER
# ============================================================================

router = APIRouter(prefix="/predict", tags=["Plant Disease Detection"])


def classify_leaf(image):
    if isinstance(plant_disease_model, PlantVillageModel):
        probabilities = plant_disease_model.predict_image(image)
    else:
        batch = preprocess_image(image)
        probabilities = plant_disease_model.predict(batch, verbose=0)[0]
    return predict_disease(probabilities, class_mapping)


@router.post("/plant-disease", response_model=Dict)
async def predict_plant_disease(file: UploadFile = File(...)):
    """Return the most likely crop, disease and top three class probabilities."""
    # Check if model is loaded
    if plant_disease_model is None or not class_mapping:
        error_msg = "Plant disease model not initialized"
        logger.error(f"[503] {error_msg}")
        logger.error(f"     Model loaded: {plant_disease_model is not None}")
        logger.error(f"     Classes loaded: {len(class_mapping) > 0 if class_mapping else False}")
        raise HTTPException(
            status_code=503,
            detail=f"{error_msg}. Model: {plant_disease_model is not None}, Classes: {len(class_mapping) if class_mapping else 0}"
        )
    
    if file.content_type not in {"image/jpeg", "image/jpg", "image/png"}:
        raise HTTPException(status_code=400, detail="Please upload a JPEG or PNG leaf image.")
    try:
        image_data = await file.read(10 * 1024 * 1024 + 1)
        if len(image_data) > 10 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Please upload an image under 10 MB.")
        with Image.open(io.BytesIO(image_data), formats=["JPEG", "PNG"]) as source:
            if source.width * source.height > 25_000_000:
                raise HTTPException(status_code=413, detail="Please use a smaller image.")
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="Image could not be read. Try another JPEG or PNG.")

    if min(image.size) < 32 or np.asarray(image.resize((64, 64))).std(axis=(0, 1)).max() < 2:
        raise HTTPException(status_code=400, detail="Please upload a clear, detailed leaf photo.")

    try:
        result = await run_in_threadpool(classify_leaf, image)

        # Log prediction with cleaned names
        logger.info(f"[SUCCESS] Prediction: {result['crop']} - {result['disease']} ({result['confidence']:.2%})")
        
        # Build response in the format expected by frontend
        # The frontend expects "prediction" field in "Disease_Crop" format with raw names
        raw_disease = result.get('raw_disease', result['disease'].replace(' ', '_'))
        raw_crop = result.get('raw_crop', result['crop'].replace(' ', '_'))
        
        # Create prediction label in "Disease_Crop" format (single underscore)
        # Using raw names to preserve original case and match REMEDIES dictionary keys
        prediction_label = f"{raw_disease}_{raw_crop}"
        
        # Prepare response with all necessary fields
        response_data = {
            "prediction": prediction_label,  # Format: "Disease_Crop" (e.g., "Early_blight_Tomato")
            "confidence": result['confidence'],
            "crop": result['crop'],  # Cleaned crop name for display
            "disease": result['disease'],  # Cleaned disease name for display
            "severity": result['severity'],
            "warning": result['warning'],
            "top_3": result['top_3']
        }
        
        return JSONResponse(content=response_data)
        
    except HTTPException:
        raise  # Re-raise HTTPException as-is
    except Exception as e:
        logger.error(f"[500] Prediction error: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(
            status_code=500,
            detail="Leaf analysis failed. Try another photo."
        )


@router.get("/plant-disease/health")
async def health_check():
    """
    Health check endpoint for plant disease detection service.
    
    Returns:
        Service status and configuration
    """
    return {
        "status": "healthy" if plant_disease_model is not None else "unhealthy",
        "model_loaded": plant_disease_model is not None,
        "model": ("plantvillage-mobilenet-v2" if isinstance(plant_disease_model, PlantVillageModel)
                  else "keras" if plant_disease_model is not None else None),
        "total_classes": len(class_names),
        "image_size": IMAGE_SIZE,
        "sample_classes": class_names[:5] if class_names else []
    }


# ============================================================================
# STARTUP EVENT
# ============================================================================

async def startup_event():
    """Use the trained Keras model when available, otherwise use PlantVillage."""
    global plant_disease_model, class_names, class_mapping

    try:
        if MODEL_PATH.is_file():
            if CLASS_NAMES_PATH.is_file():
                names = [line.strip() for line in CLASS_NAMES_PATH.read_text(encoding="utf-8").splitlines()
                         if line.strip()]
            else:
                names = extract_class_names_from_dataset(DATASET_PATH)
            model = await run_in_threadpool(load_plant_disease_model, MODEL_PATH)
        else:
            logger.info("Local Keras weights absent, using PlantVillage MobileNetV2")
            model = await run_in_threadpool(PlantVillageModel)
            names = LABELS

        if (not names or len(set(names)) != len(names) or model.output_shape[-1] != len(names)
                or any("___" not in name for name in names)):
            raise ValueError("Leaf model output and disease labels do not match")
        plant_disease_model = model
        class_names = names
        class_mapping = create_class_mapping(names)
        logger.info("Leaf model ready with %s labels", len(names))
    except Exception as e:
        logger.error(f"[ERROR] Failed to initialize Plant Disease Detection: {str(e)}")
        logger.error(traceback.format_exc())
        logger.error("   Plant disease detection endpoint will not be available.")
        plant_disease_model = None
        class_names = []
        class_mapping = {}
        # Don't raise - allow app to start without this feature


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_model_info() -> Dict:
    """Get information about loaded model and classes."""
    if plant_disease_model is None:
        return {"status": "not_loaded"}
    
    return {
        "status": "loaded",
        "model_path": str(CACHE if isinstance(plant_disease_model, PlantVillageModel) else MODEL_PATH),
        "total_classes": len(class_names),
        "input_shape": str(plant_disease_model.input_shape),
        "output_shape": str(plant_disease_model.output_shape),
        "classes": class_names
    }


if __name__ == "__main__":
    # For testing purposes
    import asyncio
    
    async def test_service():
        """Test service initialization"""
        await startup_event()
        print("\n" + "="*60)
        print("Plant Disease Detection Service - Test Results")
        print("="*60)
        print(f"\n[SUCCESS] Service Status: {'Ready' if plant_disease_model else 'Failed'}")
        print(f"📊 Total Classes: {len(class_names)}")
        print(f"📁 Dataset Path: {DATASET_PATH}")
        print(f"[BOT] Model Path: {MODEL_PATH}")
        print(f"\n🏷️  Sample Classes:")
        for i, cls in enumerate(class_names[:10], 1):
            print(f"   {i}. {cls}")
        print("="*60)
    
    asyncio.run(test_service())

