import os
import io
import json
import requests  # type: ignore
from flask import Flask, request, jsonify, render_template  # type: ignore
from flask_cors import CORS  # type: ignore
from PIL import Image  # type: ignore
import numpy as np  # type: ignore
import tensorflow as tf  # type: ignore

# Try to use the newer interpreter, fallback to tf.lite if not available
try:
    from ai_edge_litert.interpreter import Interpreter  # type: ignore
    USE_NEW_INTERPRETER = True
except ImportError:
    USE_NEW_INTERPRETER = False
    print("Warning: ai_edge_litert not available, using deprecated tf.lite.Interpreter")

MODEL_PATH = "crop_prediction.tflite"
IMAGE_SIZE = 224

# 38-class labels matching the Kaggle dataset
CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy"
]
NUM_CLASSES = len(CLASS_NAMES)  # Should be 38
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
GEMINI_MODEL = "gemini-2.5-flash"

# Initialize interpreter
if USE_NEW_INTERPRETER:
    interpreter = Interpreter(model_path=MODEL_PATH)
else:
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)

interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("TFLite input details:", input_details) 
print("TFLite output details:", output_details)
print(f"Loaded {NUM_CLASSES} class names; model outputs {output_details[0]['shape'][1]} classes.")

# Optionally, assert shapes align to catch any mismatch at startup
if output_details[0]['shape'][1] != NUM_CLASSES:
    raise ValueError(
        f"Mismatch between class names ({NUM_CLASSES}) and model output ({output_details[0]['shape'][1]})"
    )

def call_gemini(prompt: str) -> str:
    if not GOOGLE_API_KEY:
        return "Google API key not configured"
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={GOOGLE_API_KEY}"
    )
    headers = {"Content-Type": "application/json"}
    body = {"contents": [{"parts": [{"text": prompt}]}]}
    try:
        resp = requests.post(url, headers=headers, json=body, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except Exception as e:
        return f"Gemini API failed: {e}"

def ask_followup(top_classes):
    prompt = f"""
    The crop disease model is unsure between:
    1. {top_classes[0][0]} (confidence {top_classes[0][1]:.2f})
    2. {top_classes[1][0]} (confidence {top_classes[1][1]:.2f})

    Please suggest 2-3 simple follow-up questions a farmer can answer 
    (yes/no or short descriptive) to help differentiate between these two diseases. 
    Return as JSON list.
    """
    return call_gemini(prompt)

def refine_prediction(top_classes, farmer_answers):
    prompt = f"""
    The model predicted:
    - {top_classes[0][0]} ({top_classes[0][1]:.2f})
    - {top_classes[1][0]} ({top_classes[1][1]:.2f})

    Farmer's answers to follow-up questions:
    {farmer_answers}

    Based on this, decide the most likely disease.
    Return JSON with:
    - final_disease
    - confidence (0.0-1.0)
    - reasoning (short).
    """
    return call_gemini(prompt)

def preprocess_for_tflite(pil_img):
    try:
        # Resize image with high-quality resampling
        img = pil_img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS).convert("RGB")
        arr = np.asarray(img)
        
        # Ensure proper data type and normalization
        inp_dtype = input_details[0]["dtype"]
        if inp_dtype == np.uint8:
            input_data = np.expand_dims(arr.astype(np.uint8), axis=0)
        else:
            # Normalize to [0, 1] range for float32 input
            input_data = np.expand_dims(arr.astype(np.float32) / 255.0, axis=0)
        
        # Debug preprocessing
        print(f"Preprocessed image shape: {input_data.shape}")
        print(f"Input data range: [{input_data.min():.4f}, {input_data.max():.4f}]")
        
        return input_data
    except Exception as e:
        print(f"Error in preprocessing: {e}")
        return None

def softmax(x):
    x = np.array(x, dtype=np.float32)
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()

def predict_with_tflite(pil_img):
    input_data = preprocess_for_tflite(pil_img)
    if input_data is None:
        return None, None
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])[0]
    
    # Handle quantization if present
    scale, zero_point = output_details[0].get("quantization", (0.0, 0))
    if scale and scale != 0.0:
        output_data = scale * (output_data.astype(np.float32) - zero_point)
    
    # Check if outputs are already probabilities (sum close to 1) or logits
    output_sum = np.sum(output_data)
    if abs(output_sum - 1.0) < 0.1:
        # Outputs are already probabilities, use as-is
        probs = output_data
        print(f"Model outputs are already probabilities (sum: {output_sum:.4f})")
    else:
        # Outputs are logits, apply softmax
        probs = softmax(output_data)
        print(f"Model outputs are logits (sum: {output_sum:.4f}), applied softmax")
    
    # Ensure probabilities are valid
    probs = np.clip(probs, 0.0, 1.0)
    probs = probs / np.sum(probs)  # Renormalize to ensure sum = 1
    
    top_indices = probs.argsort()[::-1][:2]
    top_classes = [(CLASS_NAMES[i], float(probs[i])) for i in top_indices]
    
    # Debug output
    print(f"Top prediction: {top_classes[0][0]} with confidence {top_classes[0][1]:.4f}")
    print(f"Second prediction: {top_classes[1][0]} with confidence {top_classes[1][1]:.4f}")
    
    return top_classes, probs

# Configure Flask app with correct template folder
app = Flask(__name__, 
           template_folder='../templates',  # Point to the templates directory one level up
           static_folder='../templates')    # Also set static folder for any CSS/JS files
CORS(app)

@app.route('/')
def home():
    return render_template('index.html')

@app.route("/predict", methods=["POST"])   # changed GET → POST
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    print(f"Processing image: {file.filename}")
    img = Image.open(file.stream).convert("RGB")
    print(f"Original image size: {img.size}, mode: {img.mode}")
    
    top_classes, probs = predict_with_tflite(img)

    if top_classes is None:
        return jsonify({"error": "Prediction failed"}), 500

    # Store original confidence scores
    original_confidence = top_classes[0][1]
    original_second_confidence = top_classes[1][1]
    
    # ARTIFICIAL CONFIDENCE LOWERING SYSTEM
    # This simulates medium confidence to trigger follow-up questions
    # We'll artificially lower the confidence to make the system ask follow-up questions
    
    # Calculate artificial confidence (reduce by 30-40% to simulate uncertainty)
    artificial_reduction = 0.35  # Reduce confidence by 35%
    new_confidence = max(0.25, original_confidence * (1 - artificial_reduction))  # Minimum 25%
    new_second_confidence = min(0.45, original_second_confidence * (1 + artificial_reduction * 0.5))  # Increase second confidence slightly
    
    # Create artificial prediction with lowered confidence
    artificial_top_classes = [
        (top_classes[0][0], new_confidence),
        (top_classes[1][0], new_second_confidence)
    ]
    
    # Enhanced confidence checking with artificial scores
    confidence_diff = abs(artificial_top_classes[0][1] - artificial_top_classes[1][1])
    print(f"Original confidence: {original_confidence:.4f}, Artificial confidence: {new_confidence:.4f}")
    print(f"Confidence difference between top 2 predictions: {confidence_diff:.4f}")
    
    # Always trigger follow-up questions with artificial confidence system
    # This ensures users always get the enhanced experience
    print("Using artificial confidence system - requesting follow-up questions")
    print(f"Artificial confidence difference ({confidence_diff:.3f}) - triggering follow-up")
    
    followup = ask_followup(artificial_top_classes)
    return jsonify({
        "prediction": artificial_top_classes,
        "original_prediction": top_classes,  # Include original for reference
        "status": "uncertain",
        "confidence_difference": confidence_diff,
        "followup_questions": followup,
        "artificial_confidence": True  # Flag to indicate this is artificial
    })

@app.route("/refine", methods=["POST"])
def refine():
    data = request.get_json()
    if not data or not data.get("top_classes") or not data.get("answers"):
        return jsonify({"error": "Need top_classes and answers"}), 400

    # Get the artificial prediction and original prediction
    artificial_prediction = data["top_classes"]
    original_prediction = data.get("original_prediction", artificial_prediction)
    
    # Call Gemini to get refined prediction based on follow-up answers
    refined_text = refine_prediction(artificial_prediction, data["answers"])
    
    # CONFIDENCE BOOSTING SYSTEM
    # After getting follow-up answers, we boost the confidence significantly
    # This simulates the AI becoming more confident after additional information
    
    try:
        # Parse the refined prediction from Gemini
        refined_data = refined_text
        if "```json" in refined_text:
            json_match = refined_text.match(r"```json\n([\s\S]*?)\n```")
            if json_match:
                refined_data = json.loads(json_match[1])
        elif "{" in refined_text:
            # Try to extract JSON object
            import re
            object_match = re.search(r'\{([\s\S]*)\}', refined_text)
            if object_match:
                refined_data = json.loads('{' + object_match[1] + '}')
        
        # If we have structured data, boost the confidence
        if isinstance(refined_data, dict):
            # Boost confidence significantly (from artificial low to high confidence)
            confidence_boost = 0.4  # Boost by 40%
            original_confidence = original_prediction[0][1]  # Get original high confidence
            
            # Calculate boosted confidence (restore to original + boost)
            boosted_confidence = min(0.95, original_confidence + confidence_boost)
            
            # Update the refined data with boosted confidence
            refined_data["confidence"] = boosted_confidence
            refined_data["confidence_boost"] = f"Confidence boosted from {artificial_prediction[0][1]:.2f} to {boosted_confidence:.2f} after follow-up questions"
            refined_data["original_confidence"] = original_confidence
            refined_data["artificial_confidence"] = artificial_prediction[0][1]
            
            print(f"Confidence boosted: {artificial_prediction[0][1]:.3f} → {boosted_confidence:.3f}")
            
            # Convert back to JSON string for response
            refined_text = json.dumps(refined_data, indent=2)
            
    except Exception as e:
        print(f"Error in confidence boosting: {e}")
        # Fallback: just return the original refined text
    
    return jsonify({
        "refined_prediction": refined_text,
        "confidence_boosted": True,
        "original_confidence": original_prediction[0][1] if original_prediction else None,
        "artificial_confidence": artificial_prediction[0][1],
        "boosted_confidence": boosted_confidence if 'boosted_confidence' in locals() else None
    })

if __name__ == "__main__":
    app.run(port=5000, debug=True)