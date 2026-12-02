import os, glob, io
import h5py
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import streamlit as st

st.set_page_config(page_title="Brain Tumor Segmentation", layout="centered")

# ---------- Model (same as training) ----------
def double_conv(in_c, out_c):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
        nn.Conv2d(out_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
    )

class UNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=3):
        super().__init__()
        self.enc1 = double_conv(in_channels, 32)
        self.enc2 = double_conv(32, 64)
        self.enc3 = double_conv(64, 128)
        self.enc4 = double_conv(128, 256)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = double_conv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = double_conv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = double_conv(64, 32)
        self.out = nn.Conv2d(32, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(e4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)

BASE = os.path.dirname(os.path.abspath(__file__))
COLORS = ["red", "green", "blue"]
NAMES = ["Region 1", "Region 2", "Region 3"]   # rename to your BraTS sub-regions

@st.cache_resource
def load_model():
    model = UNet()
    model.load_state_dict(torch.load(os.path.join(BASE, "brats_best.pth"), map_location="cpu"))
    model.eval()
    return model

def run_prediction(source):
    with h5py.File(source, "r") as f:
        image = f["image"][:].astype(np.float32)   # (240, 240, 4)

    raw = image[:, :, 0].copy()
    for c in range(image.shape[2]):
        ch = image[:, :, c]
        image[:, :, c] = (ch - ch.mean()) / (ch.std() + 1e-8)

    x = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        pred = (torch.sigmoid(load_model()(x)) > 0.5).float()[0].numpy()
    return raw, pred

# ---------- UI ----------
st.title("Brain Tumor Segmentation (BraTS 2020)")
st.caption("Upload one MRI slice (.h5) or pick a sample. A U-Net predicts the tumor regions. "
           "Educational demo only, not for medical use.")

samples = sorted(glob.glob(os.path.join(BASE, "samples", "*.h5")))
choice = st.radio("Input", ["Use a sample", "Upload my own file"], horizontal=True)

source = None
if choice == "Use a sample":
    if samples:
        name = st.selectbox("Sample slice", [os.path.basename(s) for s in samples])
        source = os.path.join(BASE, "samples", name)
    else:
        st.warning("No sample files found in the samples folder.")
else:
    up = st.file_uploader("Upload a BraTS slice (.h5)", type=["h5"])
    if up is not None:
        source = io.BytesIO(up.read())

if source is not None:
    try:
        raw, pred = run_prediction(source)
    except Exception as e:
        st.error(f"Could not process this file. It must be a BraTS .h5 slice. ({e})")
        st.stop()

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    axes[0].imshow(raw, cmap="gray"); axes[0].set_title("MRI slice")
    axes[1].imshow(raw, cmap="gray"); axes[1].set_title("Predicted tumor")
    for c in range(3):
        overlay = np.ma.masked_where(pred[c] == 0, pred[c])
        axes[1].imshow(overlay, cmap=ListedColormap([COLORS[c]]), alpha=0.5)
    for a in axes:
        a.axis("off")
    plt.tight_layout()
    st.pyplot(fig)

    if pred.sum() == 0:
        st.info("No tumor detected in this slice.")
    else:
        st.success("Tumor detected. Predicted area per region (pixels):")
        for c in range(3):
            st.write(f"- {NAMES[c]} ({COLORS[c]}): {int(pred[c].sum())}")