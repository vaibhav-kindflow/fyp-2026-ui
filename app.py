"""
SITS Forecasting UI - Satellite Image Time Series Forecasting with XAI

A Streamlit application for:
- Loading trained model checkpoints
- Selecting dataset sequences for prediction
- Configuring prediction parameters (lookback, months ahead)
- Running predictions and viewing visualizations
- Generating XAI (Explainable AI) outputs
"""

import os
import io
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
import torch
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from src.model import UNet3DTemporal, load_model, get_model_info
from src.dataset import SingleZoneFolderDataset
from src.loss import compute_metrics
from src.xai import XAIConfig
from src.xai.methods import run_xai_method
from src.xai.visualization import (
    visualize_xai_rgb,
    xai_summary_dict,
    plot_month_importance,
    plot_band_importance,
    rgb_from_chw,
)


# Page configuration
st.set_page_config(
    page_title="SITS Forecasting",
    page_icon="satellite",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_device() -> torch.device:
    """Get available device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_checkpoints(base_dir: str) -> List[str]:
    """Find all checkpoint files in directory."""
    checkpoints = []
    base_path = Path(base_dir)
    if base_path.exists():
        for ckpt in base_path.rglob("*.pth"):
            checkpoints.append(str(ckpt))
    return sorted(checkpoints)


def find_dataset_folders(base_dir: str) -> List[str]:
    """Find all normalized folders in dataset directory."""
    folders = []
    base_path = Path(base_dir)
    if base_path.exists():
        for norm_folder in base_path.rglob("normalized"):
            if norm_folder.is_dir():
                # Check if it contains .tif files
                if list(norm_folder.glob("*.tif")):
                    folders.append(str(norm_folder))
    return sorted(folders)


def tensor_to_rgb(tensor: torch.Tensor, cfg: XAIConfig) -> np.ndarray:
    """Convert tensor to RGB image."""
    return rgb_from_chw(tensor, cfg)


def create_sequence_preview(
    dataset: SingleZoneFolderDataset,
    cfg: XAIConfig,
) -> plt.Figure:
    """Create preview of input sequence."""
    x, y, _, zone = dataset[0]

    n_input = x.shape[0]
    n_output = y.shape[0] if y.sum() > 0 else 0
    total = n_input + n_output

    fig, axes = plt.subplots(1, total, figsize=(4 * total, 4))
    if total == 1:
        axes = [axes]

    dates = dataset.get_date_info()

    for i in range(n_input):
        rgb = tensor_to_rgb(x[i], cfg)
        axes[i].imshow(rgb)
        axes[i].set_title(f"Input {i+1}\n{dates[i] if i < len(dates) else ''}")
        axes[i].axis("off")

    for i in range(n_output):
        rgb = tensor_to_rgb(y[i], cfg)
        axes[n_input + i].imshow(rgb)
        axes[n_input + i].set_title(f"Target {i+1}\n{dates[n_input + i] if n_input + i < len(dates) else ''}")
        axes[n_input + i].axis("off")

    plt.tight_layout()
    return fig


def run_prediction(
    model: UNet3DTemporal,
    x: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Run prediction on input sequence."""
    model.eval()
    with torch.no_grad():
        x_device = x.unsqueeze(0).to(device)
        pred = model(x_device)
        pred = torch.clamp(pred, 0.0, 1.0)
    return pred.cpu()


def main():
    st.title("SITS Forecasting")
    st.markdown("### Satellite Image Time Series Forecasting with Explainable AI")

    # Initialize session state
    if "model" not in st.session_state:
        st.session_state.model = None
    if "model_config" not in st.session_state:
        st.session_state.model_config = None
    if "dataset" not in st.session_state:
        st.session_state.dataset = None
    if "prediction" not in st.session_state:
        st.session_state.prediction = None
    if "xai_results" not in st.session_state:
        st.session_state.xai_results = None

    device = get_device()

    # Sidebar
    with st.sidebar:
        st.header("Configuration")

        # Model Loading Section
        st.subheader("1. Load Model Checkpoint")

        checkpoint_dir = st.text_input(
            "Checkpoint Directory",
            value="./checkpoints",
            help="Directory containing trained model checkpoints",
        )

        # Find checkpoints
        checkpoints = find_checkpoints(checkpoint_dir)

        if checkpoints:
            selected_ckpt = st.selectbox(
                "Select Checkpoint",
                options=checkpoints,
                format_func=lambda x: Path(x).name,
            )

            if st.button("Load Model", type="primary"):
                with st.spinner("Loading model..."):
                    try:
                        # Get model info
                        info = get_model_info(selected_ckpt, str(device))
                        config_dict = info.get("config", {})

                        # Create config
                        in_channels = config_dict.get("in_channels", config_dict.get("IN_CHANNELS", 10))
                        base_channels = config_dict.get("base_channels", config_dict.get("BASE_CHANNELS", 12))
                        pred_len = config_dict.get("pred_len", config_dict.get("PRED_LEN", 3))

                        # Load model
                        model = load_model(
                            selected_ckpt,
                            in_channels=in_channels,
                            base_channels=base_channels,
                            pred_len=pred_len,
                            device=str(device),
                        )

                        st.session_state.model = model
                        st.session_state.model_config = config_dict
                        st.success(f"Model loaded! Epoch: {info.get('epoch', 'N/A')}, Val Loss: {info.get('val_loss', 'N/A'):.6f}")
                    except Exception as e:
                        st.error(f"Failed to load model: {e}")
        else:
            st.info("No checkpoints found. Upload or specify a different directory.")

            uploaded_file = st.file_uploader("Upload Checkpoint", type=["pth"])
            if uploaded_file:
                # Save to temp location
                temp_path = Path("./temp_checkpoint.pth")
                temp_path.write_bytes(uploaded_file.read())

                if st.button("Load Uploaded Model"):
                    with st.spinner("Loading model..."):
                        try:
                            info = get_model_info(str(temp_path), str(device))
                            config_dict = info.get("config", {})

                            in_channels = config_dict.get("in_channels", config_dict.get("IN_CHANNELS", 10))
                            base_channels = config_dict.get("base_channels", config_dict.get("BASE_CHANNELS", 12))
                            pred_len = config_dict.get("pred_len", config_dict.get("PRED_LEN", 3))

                            model = load_model(
                                str(temp_path),
                                in_channels=in_channels,
                                base_channels=base_channels,
                                pred_len=pred_len,
                                device=str(device),
                            )

                            st.session_state.model = model
                            st.session_state.model_config = config_dict
                            st.success("Model loaded!")
                        except Exception as e:
                            st.error(f"Failed to load model: {e}")

        st.divider()

        # Dataset Selection Section
        st.subheader("2. Select Dataset")

        dataset_dir = st.text_input(
            "Dataset Directory",
            value="./data",
            help="Root directory containing dataset zones",
        )

        # Find dataset folders
        dataset_folders = find_dataset_folders(dataset_dir)

        if dataset_folders:
            selected_folder = st.selectbox(
                "Select Zone",
                options=dataset_folders,
                format_func=lambda x: "/".join(Path(x).parts[-2:]),
            )
        else:
            selected_folder = st.text_input(
                "Or enter path to normalized folder",
                help="Path to folder containing monthly .tif files",
            )

        st.divider()

        # Parameters Section
        st.subheader("3. Parameters")

        config = st.session_state.model_config or {}

        input_len = st.number_input(
            "Look-back (input months)",
            min_value=1,
            max_value=24,
            value=config.get("input_len", config.get("INPUT_LEN", 6)),
            help="Number of past months to use as input",
        )

        pred_len = st.number_input(
            "Forecast horizon (output months)",
            min_value=1,
            max_value=12,
            value=config.get("pred_len", config.get("PRED_LEN", 3)),
            help="Number of months ahead to predict",
        )

        patch_size = st.number_input(
            "Patch Size",
            min_value=32,
            max_value=512,
            value=config.get("patch_size", config.get("PATCH_SIZE", 128)),
            help="Size of image patches",
        )

        in_channels = st.number_input(
            "Input Channels",
            min_value=1,
            max_value=20,
            value=config.get("in_channels", config.get("IN_CHANNELS", 10)),
            help="Number of spectral bands",
        )

        st.divider()

        # Load Dataset Button
        if st.button("Load Dataset", type="secondary"):
            if selected_folder and Path(selected_folder).exists():
                with st.spinner("Loading dataset..."):
                    try:
                        clamp_lo = config.get("clamp_lo", config.get("CLAMP_LO", -2.0))
                        clamp_hi = config.get("clamp_hi", config.get("CLAMP_HI", 6.0))

                        dataset = SingleZoneFolderDataset(
                            folder=selected_folder,
                            input_len=input_len,
                            pred_len=pred_len,
                            in_channels=in_channels,
                            patch_size=patch_size,
                            clamp_lo=clamp_lo,
                            clamp_hi=clamp_hi,
                            deterministic_patch=True,
                        )

                        st.session_state.dataset = dataset
                        st.session_state.prediction = None
                        st.session_state.xai_results = None
                        st.success(f"Dataset loaded: {dataset.zone}")
                    except Exception as e:
                        st.error(f"Failed to load dataset: {e}")
            else:
                st.warning("Please select a valid dataset folder.")

    # Main content area
    col1, col2 = st.columns([2, 1])

    with col1:
        # Tabs for different views
        tabs = st.tabs(["Input Preview", "Prediction", "XAI Analysis"])

        # XAI Config (shared)
        xai_cfg = XAIConfig()

        with tabs[0]:
            st.header("Input Sequence Preview")

            if st.session_state.dataset is not None:
                dataset = st.session_state.dataset

                # Show sequence info
                st.info(f"Zone: {dataset.zone} | Input: {dataset.input_len} months | Predict: {dataset.pred_len} months")

                # Date info
                dates = dataset.get_date_info()
                st.write("**Sequence dates:**", " -> ".join(dates[:dataset.input_len + dataset.pred_len]))

                # Preview plot
                fig = create_sequence_preview(dataset, xai_cfg)
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("Load a dataset to see the input sequence preview.")

        with tabs[1]:
            st.header("Prediction Results")

            if st.session_state.model is not None and st.session_state.dataset is not None:
                if st.button("Run Prediction", type="primary", key="run_pred"):
                    with st.spinner("Running prediction..."):
                        dataset = st.session_state.dataset
                        model = st.session_state.model

                        x, y, _, zone = dataset[0]

                        pred = run_prediction(model, x, device)

                        st.session_state.prediction = {
                            "x": x,
                            "y": y,
                            "pred": pred,
                            "zone": zone,
                        }

                        st.success("Prediction complete!")

                if st.session_state.prediction is not None:
                    pred_data = st.session_state.prediction
                    x = pred_data["x"]
                    y = pred_data["y"]
                    pred = pred_data["pred"]

                    # Compute metrics if ground truth available
                    if y.sum() > 0:
                        metrics = compute_metrics(pred, y.unsqueeze(0))

                        # Display metrics
                        metric_cols = st.columns(5)
                        metric_cols[0].metric("MAE", f"{metrics['MAE']:.4f}")
                        metric_cols[1].metric("MSE", f"{metrics['MSE']:.4f}")
                        metric_cols[2].metric("RMSE", f"{metrics['RMSE']:.4f}")
                        metric_cols[3].metric("PSNR", f"{metrics['PSNR']:.2f} dB")
                        metric_cols[4].metric("SSIM", f"{metrics['SSIM']:.4f}")

                    # Visualization
                    n_pred = pred.shape[1]

                    st.subheader("Predicted Frames")
                    pred_cols = st.columns(n_pred)
                    for i in range(n_pred):
                        with pred_cols[i]:
                            rgb = tensor_to_rgb(pred[0, i], xai_cfg)
                            st.image(rgb, caption=f"Predicted Month {i+1}", use_container_width=True)

                    if y.sum() > 0:
                        st.subheader("Ground Truth")
                        gt_cols = st.columns(n_pred)
                        for i in range(n_pred):
                            with gt_cols[i]:
                                rgb = tensor_to_rgb(y[i], xai_cfg)
                                st.image(rgb, caption=f"Ground Truth Month {i+1}", use_container_width=True)

                        st.subheader("Difference")
                        diff_cols = st.columns(n_pred)
                        for i in range(n_pred):
                            with diff_cols[i]:
                                pred_rgb = tensor_to_rgb(pred[0, i], xai_cfg)
                                gt_rgb = tensor_to_rgb(y[i], xai_cfg)
                                diff = np.abs(pred_rgb - gt_rgb)
                                st.image(diff, caption=f"Difference Month {i+1}", use_container_width=True)
            else:
                st.info("Load both a model and dataset to run predictions.")

        with tabs[2]:
            st.header("XAI Analysis")

            if st.session_state.model is not None and st.session_state.prediction is not None:
                # XAI Configuration
                with st.expander("XAI Configuration", expanded=True):
                    xai_col1, xai_col2 = st.columns(2)

                    with xai_col1:
                        xai_method = st.selectbox(
                            "XAI Method",
                            options=["saliency", "ig", "occlusion"],
                            format_func=lambda x: {
                                "saliency": "Saliency (Gradient)",
                                "ig": "Integrated Gradients",
                                "occlusion": "Occlusion Sensitivity",
                            }[x],
                        )

                        target_type = st.selectbox(
                            "Target Type",
                            options=["error_abs", "error_mse", "prediction"],
                            format_func=lambda x: {
                                "error_abs": "Absolute Error",
                                "error_mse": "MSE Error",
                                "prediction": "Prediction Value",
                            }[x],
                        )

                    with xai_col2:
                        target_mode = st.selectbox(
                            "Target Mode",
                            options=["full_mean", "pixel", "patch"],
                        )

                        t_out = st.number_input(
                            "Target Time Step",
                            min_value=0,
                            max_value=st.session_state.prediction["pred"].shape[1] - 1,
                            value=0,
                        )

                    # RGB band selection
                    st.write("**RGB Band Selection** (for visualization)")
                    rgb_cols = st.columns(3)
                    with rgb_cols[0]:
                        r_band = st.number_input("R Band", 0, in_channels - 1, 2)
                    with rgb_cols[1]:
                        g_band = st.number_input("G Band", 0, in_channels - 1, 1)
                    with rgb_cols[2]:
                        b_band = st.number_input("B Band", 0, in_channels - 1, 0)

                if st.button("Run XAI Analysis", type="primary", key="run_xai"):
                    with st.spinner(f"Running {xai_method} analysis..."):
                        # Update XAI config
                        xai_cfg.target_type = target_type
                        xai_cfg.target_mode = target_mode
                        xai_cfg.t_out = t_out
                        xai_cfg.rgb_bands = (r_band, g_band, b_band)

                        pred_data = st.session_state.prediction
                        x = pred_data["x"].unsqueeze(0).to(device)
                        y = pred_data["y"].unsqueeze(0).to(device)
                        model = st.session_state.model

                        pred, pix_attr, per_month, per_band = run_xai_method(
                            model, x, y, xai_method, xai_cfg
                        )

                        st.session_state.xai_results = {
                            "method": xai_method,
                            "pred": pred.cpu(),
                            "pix_attr": pix_attr.cpu() if torch.is_tensor(pix_attr) else pix_attr,
                            "per_month": per_month.cpu() if torch.is_tensor(per_month) else per_month,
                            "per_band": per_band.cpu() if torch.is_tensor(per_band) else per_band,
                            "config": xai_cfg,
                            "x": x.cpu(),
                            "y": y.cpu(),
                        }

                        st.success("XAI analysis complete!")

                if st.session_state.xai_results is not None:
                    xai_results = st.session_state.xai_results

                    # Main XAI visualization
                    st.subheader("Attribution Visualization")

                    mae, fig = visualize_xai_rgb(
                        xai_results["x"],
                        xai_results["pred"],
                        xai_results["y"],
                        xai_results["pix_attr"],
                        xai_results["config"],
                        show_inline=False,
                    )

                    # Convert figure to image
                    buf = io.BytesIO()
                    fig_main = plt.figure(figsize=(24, 5))

                    # Recreate the visualization for Streamlit
                    x_vis = xai_results["x"]
                    pred_vis = xai_results["pred"]
                    y_vis = xai_results["y"]
                    pix_attr = xai_results["pix_attr"]
                    cfg = xai_results["config"]

                    # Create visualization
                    _, vis_fig = visualize_xai_rgb(
                        x_vis, pred_vis, y_vis, pix_attr, cfg,
                        show_inline=False,
                    )

                    # Show using matplotlib
                    st.pyplot(plt.gcf())
                    plt.close()

                    # Importance plots
                    st.subheader("Attribution Analysis")

                    imp_col1, imp_col2 = st.columns(2)

                    with imp_col1:
                        st.write("**Temporal Importance**")
                        per_month = xai_results["per_month"]
                        if torch.is_tensor(per_month):
                            per_month = per_month.numpy()
                        fig_month = plot_month_importance(per_month)
                        st.pyplot(fig_month)
                        plt.close(fig_month)

                    with imp_col2:
                        st.write("**Spectral Importance**")
                        per_band = xai_results["per_band"]
                        if torch.is_tensor(per_band):
                            per_band = per_band.numpy()
                        fig_band = plot_band_importance(per_band, top_k=10)
                        st.pyplot(fig_band)
                        plt.close(fig_band)

                    # Summary JSON
                    with st.expander("XAI Summary JSON"):
                        summary = xai_summary_dict(
                            zone=st.session_state.prediction["zone"],
                            method=xai_results["method"],
                            cfg=xai_results["config"],
                            mae=mae,
                            per_m=xai_results["per_month"],
                            per_b=xai_results["per_band"],
                            pix_attr=xai_results["pix_attr"],
                            png_path="<not saved>",
                        )
                        st.json(summary)
            else:
                st.info("Run a prediction first to enable XAI analysis.")

    with col2:
        st.header("Status")

        # Model status
        st.subheader("Model")
        if st.session_state.model is not None:
            st.success("Loaded")
            if st.session_state.model_config:
                with st.expander("Model Config"):
                    st.json(st.session_state.model_config)
        else:
            st.warning("Not loaded")

        # Dataset status
        st.subheader("Dataset")
        if st.session_state.dataset is not None:
            st.success(f"Zone: {st.session_state.dataset.zone}")
            st.write(f"- Input months: {st.session_state.dataset.input_len}")
            st.write(f"- Predict months: {st.session_state.dataset.pred_len}")
            st.write(f"- Patch size: {st.session_state.dataset.P}")
            st.write(f"- Has future: {st.session_state.dataset.use_future}")
        else:
            st.warning("Not loaded")

        # Device info
        st.subheader("Device")
        st.info(f"Using: {device}")

        # Quick actions
        st.subheader("Quick Actions")

        if st.button("Clear All", type="secondary"):
            st.session_state.model = None
            st.session_state.model_config = None
            st.session_state.dataset = None
            st.session_state.prediction = None
            st.session_state.xai_results = None
            st.rerun()


if __name__ == "__main__":
    main()
