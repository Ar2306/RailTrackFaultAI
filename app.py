import os
import numpy as np
import socket
import time
import cv2
import tensorflow as tf
from flask import Flask, request, render_template, Response, stream_with_context
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg16_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.applications.inception_v3 import preprocess_input as inception_preprocess
from tensorflow.keras.applications.convnext import preprocess_input as convnext_preprocess
from ultralytics import YOLO
import uuid

# Try to import Roboflow inference with fallback
try:
    from inference import get_model
    ROBOWFLOW_AVAILABLE = True
    print("Roboflow Inference package loaded successfully")
except ImportError as e:
    ROBOWFLOW_AVAILABLE = False
    print(f"Roboflow Inference package not available: {e}")
    print("Install with: pip install inference inference-cli")

try:
    import supervision as sv
    SUPERVISION_AVAILABLE = True
    print("Supervision package loaded successfully")
except ImportError as e:
    SUPERVISION_AVAILABLE = False
    print(f"Supervision package not available: {e}")
    print("Install with: pip install supervision")

# -------------------------------
# Flask setup
# -------------------------------
app = Flask(__name__)

# Update these paths according to your directory structure
BASE_STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
UPLOAD_FOLDER = os.path.join(BASE_STATIC, "uploads")
ANNOTATE_FOLDER = os.path.join(UPLOAD_FOLDER, "annotate")
ROBOFLOW_ANNOTATE_FOLDER = os.path.join(UPLOAD_FOLDER, "roboflow_annotate")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(ANNOTATE_FOLDER, exist_ok=True)
os.makedirs(ROBOFLOW_ANNOTATE_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["ANNOTATE_FOLDER"] = ANNOTATE_FOLDER
app.config["ROBOFLOW_ANNOTATE_FOLDER"] = ROBOFLOW_ANNOTATE_FOLDER

# -------------------------------
# Load models with error handling
# -------------------------------
def load_model_safe(model_path, input_shape=(224, 224, 3)):
    """Load model with proper input shape handling"""
    try:
        model = load_model(model_path)
        # Check if we need to fix input shape
        if hasattr(model, 'layers') and model.layers:
            first_layer = model.layers[0]
            if hasattr(first_layer, 'input_shape'):
                print(f"Model input shape: {first_layer.input_shape}")
        return model
    except Exception as e:
        print(f"Error loading model {model_path}: {e}")
        # Try to load with custom objects or different method
        try:
            model = tf.keras.models.load_model(model_path, compile=False)
            return model
        except Exception as e2:
            print(f"Second attempt failed: {e2}")
            return None

# Update model paths according to your directory structure
models = {
    "VGG16": {
        "model": load_model_safe("/Users/anand/Documents/mini_project/models/best_vgg16.keras"),
        "preprocess": vgg16_preprocess,
        "input_size": (224, 224)
    },
    "ResNet50": {
        "model": load_model_safe("/Users/anand/Documents/mini_project/models/best_resnet50 (1).keras"),
        "preprocess": resnet_preprocess,
        "input_size": (224, 224)
    },
    "EfficientNetB0": {
        "model": load_model_safe("/Users/anand/Documents/mini_project/models/best_efficientnet.keras"),
        "preprocess": efficientnet_preprocess,
        "input_size": (224, 224)
    },
    "InceptionV3": {
        "model": load_model_safe("/Users/anand/Documents/mini_project/models/best_inception_v3.keras"),
        "preprocess": inception_preprocess,
        "input_size": (299, 299)
    },
    "ConvNeXt": {
        "model": load_model_safe("/Users/anand/Documents/mini_project/models/best_convnext.keras"),
        "preprocess": convnext_preprocess,
        "input_size": (224, 224)
    }
}

# Remove any failed model loads
models = {name: info for name, info in models.items() if info["model"] is not None}
print(f"Successfully loaded {len(models)} models: {list(models.keys())}")

roboflow_model = None
if ROBOWFLOW_AVAILABLE:
    try:
        roboflow_model = get_model(model_id="railway-track-crack-model-guwv4/1", api_key="svON3aS5v5hurtAB1KZf")
        print("Roboflow model loaded successfully")
    except Exception as e:
        print(f"Error loading Roboflow model: {e}")
        roboflow_model = None
else:
    print("Roboflow not available - skipping Roboflow model initialization")

# -------------------------------
# Ensemble Learning - Adaptive Model
# -------------------------------
class AdaptiveEnsemble:
    def __init__(self, models):
        self.models = models
        self.model_weights = {name: 1.0 for name in models.keys()}
        self.performance_history = {name: [] for name in models.keys()}
    
    def update_weights(self, predictions, ground_truth=None):
        """Update weights based on prediction consistency"""
        if ground_truth is None:
            # Use ensemble consensus as pseudo-ground truth
            ensemble_decision = self.calculate_ensemble(predictions)
            ground_truth = ensemble_decision["label"]
        
        for model_name, prediction in predictions.items():
            is_correct = (prediction["label"] == ground_truth)
            confidence = float(prediction["confidence"].replace("%", "")) / 100
            
            # Update performance history
            self.performance_history[model_name].append(is_correct)
            if len(self.performance_history[model_name]) > 10:
                self.performance_history[model_name].pop(0)
            
            # Calculate accuracy and update weight
            accuracy = np.mean(self.performance_history[model_name]) if self.performance_history[model_name] else 0.5
            self.model_weights[model_name] = accuracy * confidence
    
    def calculate_ensemble(self, predictions):
        """Calculate weighted ensemble prediction"""
        total_weight = sum(self.model_weights.values())
        weighted_defect_prob = 0
        
        for model_name, prediction in predictions.items():
            weight = self.model_weights[model_name] / total_weight
            is_defective = (prediction["label"] == "Defective")
            confidence = float(prediction["confidence"].replace("%", "")) / 100
            
            if is_defective:
                weighted_defect_prob += weight * confidence
            else:
                weighted_defect_prob += weight * (1 - confidence)
        
        ensemble_label = "Defective" if weighted_defect_prob > 0.5 else "Non Defective"
        ensemble_confidence = abs(weighted_defect_prob - 0.5) * 2 * 100
        
        return {
            "label": ensemble_label,
            "confidence": f"{ensemble_confidence:.2f}%",
            "defect_probability": f"{(weighted_defect_prob * 100):.2f}%",
            "method": "Adaptive Ensemble",
            "weights": self.model_weights.copy()
        }

# Initialize adaptive ensemble
adaptive_ensemble = AdaptiveEnsemble(models)

# -------------------------------
# Progress tracking
# -------------------------------
progress = {"value": 0, "message": ""}

def set_progress(value, message=""):
    progress["value"] = value
    progress["message"] = message

@app.route("/progress_stream")
def progress_stream():
    def generate():
        last_value = -1
        while True:
            if progress["value"] != last_value:
                yield f"data:{progress['value']}|{progress['message']}\n\n"
                last_value = progress["value"]
            if progress["value"] >= 100:
                break
            time.sleep(0.3)
    return Response(stream_with_context(generate()), mimetype="text/event-stream")

# -------------------------------
# Image preprocessing with 3-channel fix
# -------------------------------
def preprocess_image(img_path, target_size=(224, 224), preprocess_func=None):
    try:
        # Load image in RGB mode to ensure 3 channels
        img = load_img(img_path, target_size=target_size, color_mode='rgb')
        img_array = img_to_array(img)
        
        # Ensure we have 3 channels
        if img_array.shape[-1] != 3:
            print(f"Warning: Image has {img_array.shape[-1]} channels, converting to 3 channels")
            # Convert grayscale to RGB by duplicating channels
            if len(img_array.shape) == 2:  # Grayscale
                img_array = np.stack([img_array] * 3, axis=-1)
            elif img_array.shape[-1] == 1:  # Single channel
                img_array = np.concatenate([img_array] * 3, axis=-1)
            elif img_array.shape[-1] == 4:  # RGBA
                img_array = img_array[:, :, :3]  # Remove alpha channel
        
        img_array = np.expand_dims(img_array, axis=0)
        if preprocess_func:
            img_array = preprocess_func(img_array)
        return img_array
    except Exception as e:
        print(f"Error preprocessing image {img_path}: {e}")
        # Fallback: use OpenCV to load image
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, target_size)
            img_array = img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            if preprocess_func:
                img_array = preprocess_func(img_array)
            return img_array
        raise

# -------------------------------
# Classifier prediction
# -------------------------------
def get_prediction(model_info, img_path):
    try:
        img_array = preprocess_image(
            img_path,
            target_size=model_info["input_size"],
            preprocess_func=model_info["preprocess"]
        )

        model = model_info["model"]
        pred_prob = model.predict(img_array, verbose=0)[0][0]

        # Note: Your ConvNeXt model uses sigmoid activation with binary classification
        # Adjust this logic if your label mapping is different
        if pred_prob >= 0.5:
            label = "Non Defective"
            confidence = pred_prob
        else:
            label = "Defective"
            confidence = 1 - pred_prob

        return {"label": label, "confidence": f"{confidence*100:.2f}%"}
    except Exception as e:
        print(f"Error in model prediction: {e}")
        return {"label": "Error", "confidence": "0%"}

def annotate_image(img_path, detections, output_path):
    try:
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Image not found at {img_path}")

        for det in detections:
            x1, y1, x2, y2 = map(int, det["bbox"])
            label_text = f'{det["class"]}:{det["confidence"]}'
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, label_text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, img)
        return True
    except Exception as e:
        print(f"Error annotating image: {e}")
        return False

# -------------------------------
# Roboflow prediction
# -------------------------------
def roboflow_predict(img_path):
    if not ROBOWFLOW_AVAILABLE or roboflow_model is None:
        return [], None
    
    try:
        image = cv2.imread(img_path)
        if image is None:
            return [], None
        
        # run inference
        results = roboflow_model.infer(image)[0]
        
        # Format detections for display
        roboflow_detections = []
        
        # Simple annotation without supervision
        annotated_image = image.copy()
        
        # Check if results have predictions
        if hasattr(results, 'predictions') and results.predictions:
            for pred in results.predictions:
                x = pred.x
                y = pred.y
                width = pred.width
                height = pred.height
                confidence = pred.confidence
                class_name = pred.class_name
                class_id = getattr(pred, 'class_id', 0)
                
                x1 = int(x - width/2)
                y1 = int(y - height/2)
                x2 = int(x + width/2)
                y2 = int(y + height/2)
                
                roboflow_detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "class": class_id,
                    "class_name": class_name,
                    "confidence": f"{confidence*100:.2f}%"
                })
                
                # Draw bounding box
                cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (255, 0, 0), 2)
                label_text = f'{class_name}: {confidence*100:.1f}%'
                cv2.putText(annotated_image, label_text, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        return roboflow_detections, annotated_image
        
    except Exception as e:
        print(f"Error in Roboflow prediction: {e}")
        return [], None

# -------------------------------
# Routes
# -------------------------------
@app.route("/")
def home():
    return render_template("home.html")

@app.route('/about')
def about():
    return render_template('about.html')

@app.route("/output", methods=["POST"])
def predict():
    if "file" not in request.files:
        return "No file uploaded", 400

    file = request.files["file"]
    if file.filename == "":
        return "No selected file", 400

    # Generate a safe filename without spaces or special characters
    original_filename = file.filename
    file_ext = os.path.splitext(original_filename)[1]
    safe_filename = f"{uuid.uuid4().hex}{file_ext}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], safe_filename)
    file.save(filepath)

    confidences = []
    classifier_results = {}

    total_models = len(models)
    if total_models == 0:
        return "No models available for prediction", 500

    # Run individual models
    for i, (name, info) in enumerate(models.items(), start=1):
        set_progress(int((i / (total_models + 3)) * 100), f"Running {name} model...")
        result = get_prediction(info, filepath)
        classifier_results[name] = result
        try:
            conf = float(result["confidence"].replace("%", ""))
            confidences.append(conf)
        except:
            confidences.append(0.0)
        time.sleep(0.5)

    # Calculate average confidence
    avg_confidence = np.mean(confidences) if confidences else 0.0

    # Run Ensemble Learning
    set_progress(80, "Running Ensemble Analysis...")
    adaptive_ensemble.update_weights(classifier_results)
    adaptive_result = adaptive_ensemble.calculate_ensemble(classifier_results)

    # Run Roboflow Detection
    roboflow_detections = []
    roboflow_filename = safe_filename
    if ROBOWFLOW_AVAILABLE and roboflow_model is not None:
        set_progress(90, "Running Roboflow detection...")
        roboflow_detections, roboflow_annotated_image = roboflow_predict(filepath)
        if roboflow_annotated_image is not None:
            roboflow_filename = "roboflow_annotated_" + safe_filename
            roboflow_path = os.path.join(app.config["ROBOFLOW_ANNOTATE_FOLDER"], roboflow_filename)
            cv2.imwrite(roboflow_path, roboflow_annotated_image)

    # Determine severity based on ensemble result
    adaptive_confidence = float(adaptive_result["confidence"].replace("%", ""))
    if adaptive_confidence > 90:
        severity = "Critical"
    elif adaptive_confidence > 70:
        severity = "High"
    elif adaptive_confidence > 50:
        severity = "Medium"
    else:
        severity = "Low"
    
    adaptive_result["severity_level"] = severity

    set_progress(100, "Complete")

    return render_template(
        "output.html",
        filename=safe_filename,
        original_filename=original_filename,
        classifier_results=classifier_results,
        avg_confidence=f"{avg_confidence:.2f}%",
        severity_level=severity,
        roboflow_image=os.path.join("uploads/roboflow_annotate", roboflow_filename),
        roboflow_detections=roboflow_detections,
        adaptive_result=adaptive_result
    )

# -------------------------------
# Dynamic Port Allocation
# -------------------------------
def find_free_port(start_port=5000, max_port=5010):
    for port in range(start_port, max_port):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("localhost", port)) != 0:
                return port
    raise OSError("No free ports found.")

if __name__ == "__main__":
    port = find_free_port()
    print(f"Running Flask on http://127.0.0.1:{port}")
    print(f"Available models: {list(models.keys())}")
    print(f"Total models loaded: {len(models)}")
    print(f"Roboflow available: {ROBOWFLOW_AVAILABLE and roboflow_model is not None}")
    print(f"Ensemble model initialized with adaptive learning")
    app.run(host="0.0.0.0", port=port, debug=True, use_reloader=True)