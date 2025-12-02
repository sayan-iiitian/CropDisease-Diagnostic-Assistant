import re, os
import json
import uuid
from typing import Any, Dict, List, Optional, Tuple

import requests  
from flask import Flask, request, jsonify, render_template  
from flask_cors import CORS 
from PIL import Image  
import numpy as np  
import tensorflow as tf

# Try to load .env file if it exists
try:
    from dotenv import load_dotenv
    load_dotenv()
    print("✅ Loaded environment variables from .env file")
except ImportError:
    print("ℹ️  python-dotenv not installed, using system environment variables only")  

# Try to use the newer ai_edge_litert interpreter first
try:
    from ai_edge_litert.interpreter import Interpreter  # type: ignore
    USE_NEW_INTERPRETER = True
except Exception:
    USE_NEW_INTERPRETER = False
    print("Warning: ai_edge_litert not available, falling back to tf.lite.Interpreter")

# ---------------------- Model/Constants ----------------------
MODEL_PATH = "crop_prediction.tflite"
IMAGE_SIZE = 224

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
    "Tomato___healthy",
]

NUM_CLASSES = len(CLASS_NAMES)
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
GEMINI_MODEL = "gemini-1.5-flash"  # Updated to stable model
GEMINI_TIMEOUT_SEC = float(os.environ.get("GEMINI_TIMEOUT_SEC", "30"))  # Increased timeout

# Debug API key status
if GOOGLE_API_KEY:
    print(f"✅ GOOGLE_API_KEY found")
else:
    print("❌ GOOGLE_API_KEY not found - Gemini features will use fallback")

def _init_interpreter():
    if USE_NEW_INTERPRETER:
        inter = Interpreter(model_path=MODEL_PATH)
    else:
        inter = tf.lite.Interpreter(model_path=MODEL_PATH)
    inter.allocate_tensors()
    return inter


interpreter = _init_interpreter()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("TFLite input details:", input_details)
print("TFLite output details:", output_details)
assert output_details[0]["shape"][1] == NUM_CLASSES, "Model output size must equal number of classes"


# ---------------------- Utilities ----------------------
def call_gemini(prompt: str) -> str:
    if not GOOGLE_API_KEY:
        return "Gemini disabled: GOOGLE_API_KEY not set"
    
    # Use the correct Gemini API endpoint
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": GOOGLE_API_KEY
    }
    
    body = {
        "contents": [{
            "parts": [{"text": prompt}]
        }],
        "generationConfig": {
            "temperature": 0.7,
            "topK": 40,
            "topP": 0.95,
            "maxOutputTokens": 1024,
        }
    }
    
    try:
        print(f"🌐 Calling Gemini API: {url}")
        resp = requests.post(url, headers=headers, json=body, timeout=GEMINI_TIMEOUT_SEC)
        print(f"📡 Response status: {resp.status_code}")
        
        if resp.status_code == 200:
            data = resp.json()
            if "candidates" in data and len(data["candidates"]) > 0:
                return data["candidates"][0]["content"]["parts"][0]["text"]
            else:
                return f"Gemini API returned unexpected format: {data}"
        else:
            error_detail = resp.text
            return f"Gemini API error {resp.status_code}: {error_detail}"
            
    except requests.exceptions.Timeout:
        return f"Gemini API timeout after {GEMINI_TIMEOUT_SEC} seconds"
    except requests.exceptions.ConnectionError:
        return "Gemini API connection error - check internet connection"
    except Exception as e:
        return f"Gemini API failed: {e}"


def preprocess(pil_img: Image.Image) -> Optional[np.ndarray]:
    try:
        img = pil_img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS).convert("RGB")
        arr = np.asarray(img)
        inp_dtype = input_details[0]["dtype"]
        if inp_dtype == np.uint8:
            input_data = np.expand_dims(arr.astype(np.uint8), axis=0)
        else:
            input_data = np.expand_dims(arr.astype(np.float32) / 255.0, axis=0)
        print(f"Preprocess: shape={input_data.shape}, dtype={input_details[0]['dtype']}")
        return input_data
    except Exception as e:
        print("Preprocess error:", e)
        return None


def softmax(x: np.ndarray) -> np.ndarray:
    x = np.array(x, dtype=np.float32)
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()


def predict_top2(pil_img: Image.Image) -> Tuple[List[Tuple[str, float]], np.ndarray]:
    inp = preprocess(pil_img)
    if inp is None:
        raise RuntimeError("Failed to preprocess image")
    interpreter.set_tensor(input_details[0]["index"], inp)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]["index"])[0]

    scale, zero_point = output_details[0].get("quantization", (0.0, 0))
    if scale and scale != 0.0:
        output = scale * (output.astype(np.float32) - zero_point)

    if abs(np.sum(output) - 1.0) < 0.1:
        probs = output
        print("Model output treated as probabilities.")
    else:
        probs = softmax(output)
        print("Model output treated as logits, applied softmax.")

    probs = np.clip(probs, 0.0, 1.0)
    probs = probs / np.sum(probs)
    top_indices = probs.argsort()[::-1][:2]
    top_classes = [(CLASS_NAMES[i], float(probs[i])) for i in top_indices]
    print(f"Top1: {top_classes[0][0]} {top_classes[0][1]:.3f} | Top2: {top_classes[1][0]} {top_classes[1][1]:.3f}")
    return top_classes, probs


def extract_crop_name(class_name: str) -> str:
    # Heuristic: everything before the triple underscores
    try:
        crop = class_name.split("___")[0]
        return crop.replace("_", " ")
    except Exception:
        return class_name


def ask_followup_questions(top_classes: List[Tuple[str, float]], history: List[Dict[str, str]]) -> List[str]:
    a, b = top_classes[0], top_classes[1]
    hist_txt = json.dumps(history, ensure_ascii=False)
    
    # Check if Gemini API is available
    if not GOOGLE_API_KEY:
        print("⚠️  GOOGLE_API_KEY not set - using fallback questions")
        questions = [
            "Do you see yellow halos around spots? (yes/no)",
            "Are lesions merging to form large dead areas? (yes/no)",
            "Describe the color of the affected area in a few words.",
            "How quickly did the symptoms appear after planting?",
            "Describe any visible insect activity or damage on the plant.",
        ]
        print(f"Generated fallback follow-up questions: {questions}")
        return questions
    
    prompt = (
        "You are helping a farmer identify the correct crop disease.\n"
        f"The model is unsure between:\n1) {a[0]} (p={a[1]:.2f})\n2) {b[0]} (p={b[1]:.2f}).\n"
        f"Conversation history so far: {hist_txt}\n"
        "Generate Dynamic follow-up questions that will help differentiate these diseases until and unless the confidence is greater than 0.9. \n"
        "Mix question types: some should be YES/NO, some should be short descriptive questions "
        "(e.g., 'Describe the shape of lesions').\n"
        "Return ONLY a JSON array of strings, no extra explanation."
    )
    
    print(f"🤖 Calling Gemini API with prompt: {prompt[:100]}...")
    text = call_gemini(prompt)
    print(f"📝 Gemini response: {text}")
    
    questions = []

    try:
        match = re.search(r"\[[\s\S]*\]", text)
        if match:
            arr = json.loads(match.group(0))
            if isinstance(arr, list):
                questions = [str(q).strip() for q in arr if q and isinstance(q, str)]
                print(f"✅ Successfully parsed {len(questions)} questions from Gemini")
    except Exception as e:
        print(f"❌ Gemini question parsing failed: {e} | raw response: {text}")

    # Fallback if Gemini fails
    if not questions:
        print("🔄 Using fallback questions due to Gemini failure")
        questions = [
            "Do you see yellow halos around spots? (yes/no)",
            "Are lesions merging to form large dead areas? (yes/no)",
            "Describe the color of the affected area in a few words.",
            "How quickly did the symptoms appear after planting?",
            "Describe any visible insect activity or damage on the plant.",
        ]
    
    print(f"📋 Final follow-up questions: {questions}")
    return questions


def refine_with_answers(top_classes: List[Tuple[str, float]], answers: List[Dict[str, str]]) -> Dict[str, Any]:
    initial_conf = top_classes[0][1]
    
    # Check if Gemini API is available
    if not GOOGLE_API_KEY:
        print("⚠️  GOOGLE_API_KEY not set - using fallback refinement logic")
        yes_count = sum(1 for a in answers if str(a.get("answer", "")).lower().startswith("y"))
        boost = 0.05 * yes_count
        final_conf = min(1.0, initial_conf + boost)
        result = {
            "final_disease": top_classes[0][0],
            "confidence": final_conf,
            "reasoning": "Fallback confidence boost based on number of positive answers (Gemini API not available)",
        }
        print(f"🔄 Fallback refinement: {result}")
        return result
    
    prompt = (
        "Refine the crop disease prediction using the following information:\n"
        f"Prediction A: {top_classes[0][0]} (p={top_classes[0][1]:.2f})\n"
        f"Prediction B: {top_classes[1][0]} (p={top_classes[1][1]:.2f})\n"
        f"Farmer answers: {json.dumps(answers, ensure_ascii=False)}\n"
        "Choose the most likely disease and return JSON with:\n"
        "Correct and update the confidence value such that the final confidence value is boosted and also should be greater than the initial confidence value.\n"
        "final_disease (string), confidence (float between 0 and 1), reasoning (short explanation)."
    )
    
    print(f"🤖 Calling Gemini API for refinement with prompt: {prompt[:100]}...")
    text = call_gemini(prompt)
    print(f"📝 Gemini refinement response: {text}")
    
    result = {}

    try:
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            result = json.loads(match.group(0))
            print(f"✅ Successfully parsed refinement result from Gemini: {result}")
    except Exception as e:
        print(f"❌ Gemini refine parsing failed: {e} | raw response: {text}")

    if not result or "final_disease" not in result:
        print("🔄 Using fallback refinement due to Gemini failure")
        # Fallback logic with progressive confidence boost
        yes_count = sum(1 for a in answers if str(a.get("answer", "")).lower().startswith("y"))
        boost = 0.05 * yes_count
        final_conf = min(1.0, initial_conf + boost)
        result = {
            "final_disease": top_classes[0][0],
            "confidence": final_conf,
            "reasoning": "Fallback confidence boost based on number of positive answers",
        }

    # Ensure final confidence >= initial confidence
    final_conf = max(float(result.get("confidence", initial_conf)), initial_conf)
    boosted_conf = round(final_conf - initial_conf, 4)

    result["confidence"] = round(final_conf, 4)
    result["boosted_confidence"] = boosted_conf
    result["initial_confidence"] = round(initial_conf, 4)

    print(f"📊 Refinement result: Initial={initial_conf:.3f}, Boosted={boosted_conf:.3f}, Final={final_conf:.3f}")

    return result

def compute_total_conf(image_conf: float, crop_conf: float, qa_conf: float, num_answers: int) -> Tuple[float, Dict[str, float]]:
    """
    Compute weighted confidence using 50/20/30 split:
    - Image classification = 50%
    - Crop name recognition = 20%
    - Q&A answers = up to 30% (scaled by number of answers, max after 5 answers)
    """
    # Dynamic scaling for QA weight: after 5 answers, QA gets full 30% contribution
    qa_weight_fraction = min(1.0, num_answers / 5.0)
    qa_weight = 0.3 * qa_weight_fraction
    total = (0.5 * image_conf) + (0.2 * crop_conf) + (qa_weight * qa_conf)
    parts = {
        "image": round(0.5 * image_conf, 4),
        "crop": round(0.2 * crop_conf, 4),
        "qa": round(qa_weight * qa_conf, 4)
    }
    return total, parts



# ---------------------- Session Store ----------------------
SESSIONS: Dict[str, Dict[str, Any]] = {}


# ---------------------- Flask App ----------------------
app = Flask(__name__, template_folder='../templates', static_folder='../templates')
CORS(app)

# Available crops for the dropdown
AVAILABLE_CROPS = [
    "Apple", "Blueberry", "Cherry", "Corn", "Grape", "Orange", 
    "Peach", "Pepper", "Potato", "Raspberry", "Soybean", 
    "Squash", "Strawberry", "Tomato"
]


@app.route("/")
def home():
    # Serve the index page for convenience so clicking the URL works
    try:
        return render_template('index.html')
    except Exception as e:
        print("Failed to render index.html:", e)
        return jsonify({"message": "API is running", "endpoints": ["/predict", "/answer", "/refine", "/health", "/crops"]})

@app.route("/crops", methods=["GET"])
def get_crops():
    """Return list of available crops for the frontend dropdown"""
    return jsonify({"crops": AVAILABLE_CROPS})

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    img = Image.open(file.stream).convert("RGB")
    print(f"Received image: {file.filename} | size={img.size} mode={img.mode}")

    # Run TFLite
    top_classes, _ = predict_top2(img)
    original_confidence = float(top_classes[0][1])  # TRUE original

    # Artificial confidence lowering to encourage follow-ups when < 90%
    lowered_image_conf = max(0.25, original_confidence * 0.65)
    print(f"Original image confidence={original_confidence:.3f} | lowered for UX={lowered_image_conf:.3f}")

    # Crop name extraction step (heuristic + optional Gemini confirmation)
    crop_name = extract_crop_name(top_classes[0][0])
    crop_confidence = 1.0  # We know the crop from class label; set high confidence
    print(f"Crop detected: {crop_name} (conf={crop_confidence:.2f}) contributes 20% weight immediately")

    # First total confidence with image+crop only
    qa_conf = 0.5  # neutral prior for Q&A that will be updated later
    total_conf, parts = compute_total_conf(lowered_image_conf, crop_confidence, qa_conf, num_answers=0)

    # Build session
    session_id = str(uuid.uuid4())
    SESSIONS[session_id] = {
        "top_classes": top_classes,
        "original_confidence": original_confidence,
        "image_conf_current": lowered_image_conf,
        "crop_name": crop_name,
        "crop_conf": crop_confidence,
        "answers": [],
        "qa_conf": qa_conf,
        "progress": [
            {
                "step": 0,
                "confidence": round(total_conf, 4),
                "parts": {k: round(v, 4) for k, v in parts.items()},
                "note": "Initial mix from image (lowered) + crop",
            }
        ],
    }

    # Ask multiple candidate questions (not limited) and return the first one
    try:
        questions = ask_followup_questions(top_classes, SESSIONS[session_id]["answers"])
    except Exception as e:
        print("ask_followup_questions failed:", e)
        questions = [
            "Do you see yellow halos around lesions? (yes/no)",
            "Are there blackened spots merging together? (yes/no)",
        ]
    # Determine if we should show follow-up questions
    should_ask_questions = total_conf < 0.9
    
    response_data = {
        "session_id": session_id,
        "status": "confident" if not should_ask_questions else "uncertain",
        "prediction": top_classes,  # Frontend expects this format
        "crop_name": crop_name,
        "original_confidence": round(original_confidence, 4),
        "current_confidence": round(total_conf, 4),
        "progressive_confidence_updates": SESSIONS[session_id]["progress"],
        "reasoning": "Model prediction combined with crop detection" + ("; follow-up needed to reach >=90%." if should_ask_questions else ".")
    }
    
    # Only include follow-up questions if uncertain
    if should_ask_questions:
        response_data["followup_questions"] = questions
    
    print("--------------------------------Debugging-------------------------------")
    print(json.dumps(response_data, indent=2))
    print("--------------------------------Debugging--------------------------------")
    
    return jsonify(response_data)


@app.route("/answer", methods=["POST"])
def answer():
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id")
    answer_text = str(data.get("answer", "")).strip()

    if not session_id or session_id not in SESSIONS:
        return jsonify({"error": "Invalid or expired session_id"}), 400
    if not answer_text:
        return jsonify({"error": "Missing answer"}), 400

    state = SESSIONS[session_id]
    state["answers"].append({"question": data.get("question", ""), "answer": answer_text})

    # Refine prediction with Gemini API
    try:
        refine = refine_with_answers(state["top_classes"], state["answers"])
    except Exception as e:
        print("refine_with_answers failed:", e)
        refine = {
            "final_disease": state["top_classes"][0][0],
            "confidence": 0.65,
            "reasoning": "Fallback refine due to API failure",
        }

    # Update QA confidence and recompute total confidence
    state["qa_conf"] = float(refine.get("confidence", 0.65))
    total_conf, parts = compute_total_conf(
        state["image_conf_current"],
        state["crop_conf"],
        state["qa_conf"],
        num_answers=len(state["answers"])
    )

    state["progress"].append({
        "step": len(state["answers"]),
        "confidence": round(total_conf, 4),
        "parts": parts,
        "note": "Updated after farmer answer"
    })

    # Compute boosted confidence relative to first step confidence (after image upload)
    initial_conf = state["progress"][0]["confidence"]  # ✅ initial after image upload
    boosted_conf = round(total_conf - initial_conf, 4)

    # Determine stop condition
    sep = abs(state["top_classes"][0][1] - state["top_classes"][1][1])
    should_stop = total_conf >= 0.9 or sep >= 0.5

    if should_stop:
        final_result = {
            "status": "final",
            "final_disease": refine.get("final_disease", state["top_classes"][0][0]),
            "initial_confidence": round(initial_conf, 4),
            "boosted_confidence": boosted_conf,
            "final_confidence": round(total_conf, 4),  # ✅ final = initial + boosted
            "progressive_confidence_updates": state["progress"],
            "reasoning": refine.get("reasoning", "Refined prediction using answers")
        }
        # Clean up session
        SESSIONS.pop(session_id, None)
        return jsonify(final_result)

    # If still uncertain, ask more questions
    next_questions = ask_followup_questions(state["top_classes"], state["answers"])
    return jsonify({
        "status": "continue",
        "session_id": session_id,
        "initial_confidence": round(initial_conf, 4),
        "boosted_confidence": boosted_conf,
        "current_confidence": round(total_conf, 4),
        "progressive_confidence_updates": state["progress"],
        "next_questions": next_questions,
        "reasoning": "Confidence improved after answer; more questions needed."
    })


@app.route("/refine", methods=["POST"])
def refine_legacy():
    # Backward-compatible endpoint for older frontend calling /refine
    # Expects: top_classes, answers, crop_name (optional)
    data = request.get_json(silent=True) or {}
    top_classes = data.get("top_classes")
    answers = data.get("answers", {})
    crop_name = data.get("crop_name", "")
    
    if not top_classes:
        return jsonify({"error": "top_classes required"}), 400
    
    # Convert answers object to list format expected by refine_with_answers
    answers_list = []
    if isinstance(answers, dict):
        for key, value in answers.items():
            if value:  # Only include non-empty answers
                answers_list.append({"question": f"Question {key}", "answer": str(value)})
    elif isinstance(answers, list):
        answers_list = answers

    # Use the same refinement logic
    refined = refine_with_answers(top_classes, answers_list)
    original_conf = float(top_classes[0][1]) if top_classes else 0.0

    # Combine with default crop + image weights for a single-shot response
    detected_crop_name = extract_crop_name(top_classes[0][0])
    crop_conf = 1.0
    image_conf = max(0.25, float(top_classes[0][1]) * 0.65)
    total, _ = compute_total_conf(image_conf, crop_conf, float(refined.get("confidence", 0.6)), len(answers_list))

    # Format the response to match what frontend expects
    refined_prediction = {
        "final_disease": refined.get("final_disease", top_classes[0][0]),
        "confidence": round(total, 4),
        "reasoning": refined.get("reasoning", "Refined using answers"),
        "original_confidence": round(original_conf, 4),
        "boosted_confidence": round(total - original_conf, 4)
    }

    return jsonify({
        "refined_prediction": refined_prediction,
        "crop_name": crop_name or detected_crop_name,
        "status": "refined"
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
