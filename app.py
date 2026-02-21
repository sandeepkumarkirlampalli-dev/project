import os
import torch
import cv2
import numpy as np
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
from PIL import Image
from torchvision import transforms as T
from model import CSRNet
from glob import glob

# --- CONFIGURATION ---
app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
device = "cuda" if torch.cuda.is_available() else "cpu"

# --- LOAD MODEL ---
def load_model():
    print("[INFO] Looking for model weights...")
    possible_files = glob("*.pth") + glob("files/*.pth") + glob("saved_weights/*.pth")
    if not possible_files:
        raise FileNotFoundError("Could not find a .pth file! Please check your directory.")
    
    model_path = possible_files[0]
    print(f"[INFO] Loading model from: {model_path}")
    
    model = CSRNet(load_weights=True).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
    model.eval()
    return model

model = load_model()

# --- HELPER FUNCTIONS ---
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def process_image(image_path):
    """
    Runs inference and generates the standard SMOOTH heatmap (Jet Colormap).
    """
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 1. Open Image
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"[ERROR] Could not open image: {e}")
        return 0, None

    # 2. Inference
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img_tensor)
        count = int(output.detach().cpu().sum().numpy())

    # 3. Generate VISUALIZATION
    # Get raw density map
    raw_density = output.detach().cpu().numpy().squeeze()
    
    # --- HEATMAP GENERATION (Matches your screenshots) ---
    
    # A. Normalize to [0, 1] range
    # This ensures the highest density area is always Red (255) 
    # and the empty area is Blue (0).
    norm_density = (raw_density - raw_density.min()) / (raw_density.max() - raw_density.min() + 1e-5)

    # B. Convert to 8-bit [0, 255]
    heatmap_uint8 = np.uint8(255 * norm_density)

    # C. Apply COLORMAP_JET
    # This creates the Blue -> Cyan -> Yellow -> Red gradient
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    # --- END VISUALIZATION ---
    
    # Resize heatmap to match original image dimensions
    img_np = np.array(img)
    heatmap_resized = cv2.resize(heatmap_colored, (img_np.shape[1], img_np.shape[0]), interpolation=cv2.INTER_LINEAR)
    
    # Convert RGB (PIL) to BGR (OpenCV)
    img_np_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    # Overlay: 50% Original + 50% Heatmap
    # I increased the heatmap strength to 0.5 (was 0.3) to make the colors pop more,
    # similar to your screenshot.
    overlay = cv2.addWeighted(img_np_bgr, 0.5, heatmap_resized, 0.5, 0)
    
    # Save Result
    filename = os.path.basename(image_path)
    result_filename = f"result_{filename}"
    result_path = os.path.join(app.config['UPLOAD_FOLDER'], result_filename)
    
    cv2.imwrite(result_path, overlay)

    return count, result_filename

# --- ROUTES ---
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            count, result_filename = process_image(filepath)
            
            return render_template('index.html', 
                                   uploaded_image=filename, 
                                   result_image=result_filename, 
                                   count=count,
                                   scrolled=True)

    return render_template('index.html')

if __name__ == "__main__":
    app.run(debug=True, port=5000)