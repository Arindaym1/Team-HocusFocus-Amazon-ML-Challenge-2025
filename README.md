# Amazon ML Challenge 2025 - Team Hocus Focus

This repository contains the final submission, documentation, and code for **Team Hocus Focus** for the Amazon ML Challenge 2025. 

## Project Overview

The core objective of this project is to build a robust **Price-Aware Text, Image, and Numeric Fusion Network** to predict the price of diverse products based on their catalog content, brand, item name, product images, and distinct numeric attributes.

### Architecture Highlights

- **Text Embeddings**: Extracted using a specifically fine-tuned `sentence-transformers/all-mpnet-base-v2` model paired with price-aware adapters for domain-specific representation.
- **Image Embeddings**: Extracted using the high-resolution `EVA02-L-14-336` (OpenCLIP) model integrated with price-aware adapters to correlate visual features with pricing.
- **Numeric Features**: Engineered using product metrics (e.g., pack count, price-per-pack estimates, and text feature lengths), subsequently log-transformed and scaled.
- **Tri-Fusion Neural Network**: A PyTorch-based feed-forward architecture featuring dedicated branches for text, images, and numeric matrices, culminating in a combined fusion head to regress the final price minimizing SMAPE loss.

## Repository Contents

- `Code Notebook Team Hocus Focus.ipynb`: The comprehensive Jupyter Notebook detailing the end-to-end pipeline:
  - Exploratory Data Analysis and Text Cleaning pipeline.
  - Text and Image embedding generation strategies.
  - The Tri-Fusion model definition, training loop using Stratified K-Fold setup.
  - Final inference logic and ensemble generation.
- `Final Submission Team HocusFocus.csv`: The finalized prediction results mapping test `sample_id` inputs to predicted `price` outputs.
- `Team HocusFocus ML approach.pdf`: An in-depth writeup detailing the rationale, architecture, and methodology behind the devised machine learning approach.
- `README.md`: This documentation file.

## Setup & Reproduction

1. **Environment:** The notebook is optimally structured for cloud environments (like Kaggle or Google Colab) with access to multi-GPU instances.
2. **Dependencies:** Ensure the installation of essential libraries including `torch`, `sentence-transformers`, `open_clip_torch`, `pandas`, and `scikit-learn`.
3. **Execution:** Due to reliance on standard Kaggle-hosted datasets, ensure the paths mapped in the notebook (e.g., `/kaggle/input/...`) align appropriately with your localized or cloud dataset mounts before executing all cells.
