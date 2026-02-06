# app_resnet.py
import streamlit as st
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import numpy as np
import os, io, itertools, shutil
from PIL import Image
import warnings
warnings.filterwarnings("ignore")

# --- Config ---
st.set_page_config(page_title="ResNet Liver Detector", layout="wide")
st.title("🩺 Liver Disease — ResNet50 (PyTorch) and CNN Model")

MODEL_PATH = r"C:\Users\A RUPESH\OneDrive\Desktop\liverfinal\liver disease.v2-release.yolov8\train\models\resnet\best_resnet_model.pth"
DATA_DIR = r"C:\Users\A RUPESH\OneDrive\Desktop\liverfinal\liver disease.v2-release.yolov8\train\dataset"
IMG_SIZE = 224

# --- Transform ---
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# --- Ensure val/ folder exists ---
train_dir = os.path.join(DATA_DIR, "train")
val_dir = os.path.join(DATA_DIR, "val")
os.makedirs(val_dir, exist_ok=True)

classes = os.listdir(train_dir)
for cls in classes:
    cls_train_path = os.path.join(train_dir, cls)
    cls_val_path = os.path.join(val_dir, cls)
    os.makedirs(cls_val_path, exist_ok=True)
    # Copy first image from train to val if empty
    if len(os.listdir(cls_val_path)) == 0:
        img = os.listdir(cls_train_path)[0]
        shutil.copy(os.path.join(cls_train_path, img), os.path.join(cls_val_path, img))

print("✅ Val dataset ready!")

# --- Load model function ---
@st.cache_resource
def load_resnet_model(model_path: str, num_classes: int = 4, device=None):
    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    new_state = {k.replace("module.", ""): v for k,v in state.items()}
    model.load_state_dict(new_state, strict=False)
    model.eval()
    return model, device

# --- Detect class names ---
def get_class_names(data_dir=DATA_DIR):
    train_dir = os.path.join(data_dir, "train")
    if os.path.exists(train_dir):
        folder = datasets.ImageFolder(train_dir)
        return folder.classes
    return ["Healthy", "FattyLiver", "Cirrhosis", "Tumor"]

class_names = get_class_names(DATA_DIR)
num_classes = len(class_names)

# --- Load model ---
model, device = None, None
try:
    model, device = load_resnet_model(MODEL_PATH, num_classes=num_classes)
    st.sidebar.success(f"Model loaded on {device}")
except Exception as e:
    st.sidebar.error(f"Error loading model: {e}")

# --- Single Image Prediction ---
st.header(" Image Disease Prediction")
uploaded = st.file_uploader("Upload image (jpg/png)", type=["jpg", "jpeg", "png"])
if uploaded is not None:
    try:
        image = Image.open(io.BytesIO(uploaded.read())).convert("RGB")
        st.image(image, caption="Uploaded image", width=350)
        if model:
            inp = transform(image).unsqueeze(0).to(device)
            with torch.no_grad():
                out = model(inp)
                probs = F.softmax(out, dim=1).cpu().numpy()[0]
                pred_idx = int(np.argmax(probs))
                pred_name = class_names[pred_idx] if pred_idx < len(class_names) else str(pred_idx)
                conf = float(probs[pred_idx]) * 100.0

            st.markdown(f"### Prediction: **{pred_name}** ({conf:.2f}%)")
            prob_table = {class_names[i]: float(probs[i]) for i in range(len(probs))}
            st.write("Probabilities:", prob_table)
            st.bar_chart(prob_table)
    except Exception as e:
        st.error(f"Prediction failed: {e}")

# --- Evaluation ---
st.header("Evaluate on Validation ")
if st.button("Run evaluation"):
    val_dir = os.path.join(DATA_DIR, "val")
    test_dir = os.path.join(DATA_DIR, "test")
    eval_dir = None
    if os.path.exists(test_dir):
        eval_dir = test_dir
    elif os.path.exists(val_dir):
        eval_dir = val_dir

    if eval_dir is None:
        st.warning(f"No val/ or test/ folder found inside {DATA_DIR}. Evaluation skipped.")
    else:
        st.info(f"Evaluating on: {eval_dir}")
        dataset = datasets.ImageFolder(eval_dir, transform=transform)
        loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=2)
        y_true, y_pred, y_score = [], [], []
        with torch.no_grad():
            for imgs, labels in loader:
                imgs = imgs.to(device)
                outs = model(imgs)
                probs = F.softmax(outs, dim=1).cpu().numpy()
                preds = np.argmax(probs, axis=1)
                y_true.extend(labels.cpu().numpy())
                y_pred.extend(preds.tolist())
                y_score.extend(probs.tolist())
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        y_score = np.array(y_score)

        # --- Metrics ---
        acc = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

        st.subheader("Metrics")
        st.write(f"**Accuracy:** {acc:.4f}")
        st.write(f"**Precision (weighted):** {precision:.4f}")
        st.write(f"**Recall (weighted):** {recall:.4f}")
        st.write(f"**F1-score (weighted):** {f1:.4f}")

        

        # --- ROC Curve ---
        st.subheader("ROC Curves & AUC (One-vs-Rest)")
        try:
            y_true_onehot = np.zeros_like(y_score)
            for i in range(len(y_true)):
                y_true_onehot[i, y_true[i]] = 1
            auc = roc_auc_score(y_true_onehot, y_score, average="weighted", multi_class="ovr")
            st.write(f"**ROC AUC (weighted, OVR):** {auc:.4f}")

            fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
            for i, cname in enumerate(class_names):
                fpr, tpr, _ = roc_curve(y_true_onehot[:, i], y_score[:, i])
                ax_roc.plot(fpr, tpr, label=f"{cname} (AUC={roc_auc_score(y_true_onehot[:, i], y_score[:, i]):.3f})")
            ax_roc.plot([0, 1], [0, 1], "k--")
            ax_roc.set_xlabel("False Positive Rate")
            ax_roc.set_ylabel("True Positive Rate")
            ax_roc.set_title("ROC Curves")
            ax_roc.legend(loc="lower right")
            st.pyplot(fig_roc)
        except Exception as e:
            st.warning(f"ROC/AUC calculation failed: {e}")

        st.success("✅ Evaluation finished.")
