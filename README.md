Visual ChangeNet Dataset Preparation Tool

A Gradio-based interactive tool for preparing datasets for NVIDIA Visual ChangeNet training.
It helps match test images to reference designs, generate binary defect masks from COCO annotations, and build structured training/validation/test datasets.

🧠 Overview

This repository contains a Python tool that:

✔ Loads COCO format defect annotations
✔ Generates binary defect masks
✔ Matches defective and good test images with reference images
✔ Builds a dataset suitable for ChangeNet training
✔ Provides an interactive Gradio-based GUI to label and organize images

🚀 Features

Generates binary masks from COCO annotations

Automatically suggests reference images using similarity matching

Lets users save or skip images as they process

Produces structured output folders:

A/ – test images

B/ – matched reference images

label/ – generated masks

list/ – train/test/val split files

Supports undo and skip actions

📁 Repository Contents
app_v3.py
good_images/             # (good non-defective test images)
reference_designs/       # (reference design images)
defective/_annotations.coco.json  # COCO defect annotations
output/                  # Dataset output folder
🧩 Requirements

Install dependencies:

pip install gradio opencv-python numpy pillow scikit-image
▶️ Run the Tool
python app_v3.py \
  --coco-json /path/to/defective/_annotations.coco.json \
  --reference-folder /path/to/reference_designs \
  --good-folder /path/to/good_images \
  --output-folder /path/to/output_dataset
Optional
--port 7860       # Change Gradio server port
📌 What the Tool Does

Reads COCO annotation file

Displays test images one by one:

Defective images with mask preview

Good (non-defective) images

Suggests the best-matching reference design

Allows user to save or skip

Saves results into a structured dataset

🗂 Output Structure
output/
├── A/             # test (input) images
├── B/             # reference images
├── label/         # defect masks
├── list/
│   ├── train.txt
│   ├── test.txt
│   └── val.txt
└── progress.json  # saving progress
🧪 Interactive Controls
Button	Action
Save	Save current test image pairing + mask
Skip	Skip current image
Undo Last	Undo most recent save
Gallery	Select reference image manually
💡 Notes

Train/Test/Val splitting is random (70/20/10 split by default)

The GUI is built using Gradio

Matching uses structural similarity (SSIM) between images

🎫 Troubleshooting

❗ If coco-json is missing or invalid → errors
❗ If folders contain no images → empty dataset
❗ Make sure all paths exist before running
