import os
import streamlit as st
import torch
import torchvision.models as models
import torchvision.transforms as transforms
import torch.nn.functional as F
from PIL import Image
from streamlit_paste_button import paste_image_button

# =====================================================================
# 1. PAGE SETUP & CONFIGURATION
# =====================================================================
st.set_page_config(
    page_title="Garbage Classification Dashboard",
    page_icon="♻️",
    layout="centered"
)

# Point directly to your best fine-tuned weight checkpoint file
WEIGHTS_PATH = "garbage_eff_b6_finetuned.pth"
NUM_CLASSES = 10  

# Alphabetical category mapping extracted from your dataset folder layout
CLASS_NAMES = [
    "Battery",
    "Biological",
    "Brown-Glass",
    "Cardboard",
    "Clothes",
    "Green-Glass",
    "Metal",
    "Paper",
    "Plastic",
    "White-Glass"
]

assert len(CLASS_NAMES) == NUM_CLASSES, "Mismatch: CLASS_NAMES length must equal NUM_CLASSES!"
# =====================================================================
# 2. MODEL BLUEPRINT & WEIGHT LOADING
# =====================================================================
@st.cache_resource
def load_efficientnet_model(weights_path, num_classes):
    """
    Instantiates the EfficientNet-B6 architecture, alters the classifier head,
    and loads weights cleanly onto the host CPU.
    """
    if not os.path.exists(weights_path):
        st.error(f"❌ Checkpoint file `{weights_path}` could not be located.")
        st.stop()

    # EfficientNet-B6 naturally utilizes the 56-channel entry layer layout
    model = models.efficientnet_b6(weights=None)
    
    # Re-map classification target layer to match model specs (2304 feature shape)
    in_features = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(in_features, num_classes)
    
    # Load serialized binary map into CPU context memory safely
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    
    model.eval()
    return model

# Initialize the model instance
with st.spinner("Initializing structural weight layers..."):
    model = load_efficientnet_model(WEIGHTS_PATH, NUM_CLASSES)

# =====================================================================
# 3. TENSOR TRANSFORMATION PIPELINE
# =====================================================================
# EfficientNet-B6 targets a native network inference resolution of 528x528
preprocess_transforms = transforms.Compose([
    transforms.Resize(576, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(528),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406], 
        std=[0.229, 0.224, 0.225]
    )
])

# =====================================================================
# 4. GRADIO-STYLE INTERFACE TABS
# =====================================================================
st.title("📷 Image Classification Dashboard")
st.write("Provide an input resource frame through any method below for prediction.")

tab_upload, tab_webcam, tab_clipboard = st.tabs([
    "📁 Upload Image", 
    "🎥 Take Photo", 
    "📋 Paste from Clipboard"
])

image_file = None

# --- TAB 1: FILE UPLOADER ---
with tab_upload:
    uploaded_file = st.file_uploader(
        "Drop target file here", 
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed"
    )
    if uploaded_file:
        image_file = uploaded_file

# --- TAB 2: WEBCAM CAPTURE ---
with tab_webcam:
    cam_file = st.camera_input("Position the subject within the lens boundary")
    if cam_file:
        image_file = cam_file

# --- TAB 3: CLIPBOARD PASTE ---
with tab_clipboard:
    st.write("Click the action layer below to fetch buffered raw clipboard objects:")
    pasted_image = paste_image_button(
        label="📋 Paste Image from Clipboard",
        background_color="#262730",
        hover_background_color="#ff4b4b",
        errors="ignore"
    )
    if pasted_image and pasted_image.image_data is not None:
        image_file = pasted_image.image_data

# =====================================================================
# 5. UNIFIED PROCESSING AND INFERENCE ENGINE
# =====================================================================
if image_file is not None:
    try:
        # Duck-typing evaluation guard for clipboard data structures vs buffers
        if isinstance(image_file, Image.Image):
            img = image_file.convert("RGB")
        else:
            img = Image.open(image_file).convert("RGB")
        
        # Present visual interface feedback to validation canvas
        st.image(img, caption="Staged Input Specimen", use_container_width=True)
        
        st.markdown("---")
        st.subheader("📊 Model Classification Inference")
        
        with st.spinner("Executing tensor pass through EfficientNet-B6 layers..."):
            # Prepare tensor and introduce batch dimension dimension index
            input_tensor = preprocess_transforms(img).unsqueeze(0)
            
            # Disable gradient backpropagation trackers to conserve CPU performance
            with torch.no_grad():
                logits = model(input_tensor)
                probabilities = F.softmax(logits, dim=1)[0]
            
            # Extract top 3 highest logic confidence scores
            top_prob, top_catid = torch.topk(probabilities, k=min(3, NUM_CLASSES))
            
            st.write("### 🏆 Top Predictions:")
            for i in range(len(top_prob)):
                class_idx = top_catid[i].item()
                class_name = CLASS_NAMES[class_idx]
                confidence = top_prob[i].item() * 100
                
                # Render metrics accompanied by confidence meter distributions
                st.write(f"**{class_name}**: {confidence:.2f}%")
                st.progress(confidence / 100)
            
    except Exception as e:
        st.error(f"Failed to complete inference pipeline sequence: {e}")