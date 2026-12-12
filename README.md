# PulmoScan AI

A local Flask web application for chest X-ray screening (`NORMAL` vs `PNEUMONIA`) built with PyTorch DenseNet-121, Grad-CAM visual localization, and ReportLab PDF export.

Everything runs locally on your machine; no cloud backend, database, or API key is required.

---

## Screenshots

### Upload & Sample Demo Interface
![Upload Interface](screenshots/upload_page.png)

### Side-by-Side Analysis, Grad-CAM Heatmap & Report
![Analysis Result](screenshots/analysis_result.png)

---

## How It Works

1. **Image Input:** Upload a chest radiograph (`.png`, `.jpg`, `.jpeg`) or click **Try Sample Chest X-Ray** to test immediately using `samples/sample_xray.jpg`.
2. **Classification & Grad-CAM (`cv_model.py`):** Preprocesses the image (`224x224`, ImageNet normalization), runs DenseNet-121 inference, and computes gradients from `features.denseblock4` to produce a color-mapped Grad-CAM overlay showing the regions that influenced the prediction.
3. **Preliminary Report (`report_generator.py`):** Generates a structured screening summary (Findings, Impression, Recommendations, Clinical Disclaimer) using local templates. Optionally, if `GROQ_API_KEY` is set in your environment, it uses Groq's LLM API with automatic fallback to the local template generator.
4. **PDF Export (`pdf_export.py`):** Builds a downloadable letter-sized PDF containing the detection summary, side-by-side original radiograph and Grad-CAM heatmap, report text, and disclaimer.

---

## Project Structure

```text
pulmoscan-ai/
├── app.py                  # Flask server and routes (/, /analyze, /analyze_sample, /download_report, /health)
├── cv_model.py             # DenseNet-121 wrapper and Grad-CAM heatmap generator
├── report_generator.py     # Local radiology report templates (with optional Groq API support)
├── pdf_export.py           # ReportLab PDF report builder
├── train_model.py          # PyTorch transfer-learning script for fine-tuning DenseNet-121
├── templates/
│   └── index.html          # Upload form, preview, and results view
├── static/
│   ├── style.css           # Dark UI styling
│   ├── uploads/            # Temporary uploaded X-rays and Grad-CAM outputs
│   └── reports/            # Generated PDF reports
├── samples/
│   └── sample_xray.jpg     # Built-in sample radiograph for quick testing
├── screenshots/            # UI screenshots used in this README
├── tests/
│   └── test_app.py         # Unit and Flask route tests
├── LICENSE                 # MIT License
└── requirements.txt        # Python dependencies
```

---

## Local Setup

### 1. Create a virtual environment and install dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the application

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser. Click **Try Sample Chest X-Ray** or upload your own radiograph to view the Grad-CAM heatmap and download the PDF report.

> **Optional LLM Enhancement:** The app works completely offline out of the box. If you prefer LLM-phrased report text, set `GROQ_API_KEY` before starting `app.py`:
> ```powershell
> $env:GROQ_API_KEY="your_key_here"
> ```

---

## Fine-Tuning on a Chest X-Ray Dataset

By default, if `model/xray_densenet121.pth` is not present, `cv_model.py` initializes DenseNet-121 with pretrained ImageNet backbone weights and a 2-class output layer for demonstration purposes.

To train the classifier head and backbone on a labeled chest X-ray dataset (such as Kaggle's Chest X-Ray Pneumonia dataset), organize the data as:

```text
dataset/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── val/
    ├── NORMAL/
    └── PNEUMONIA/
```

Then run:

```bash
python train_model.py --data_dir dataset --output_dir model --epochs 5 --batch_size 32 --lr 0.001
```

This saves the best validation checkpoint to `model/xray_densenet121.pth`, which `cv_model.py` loads automatically on startup.

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## License & Disclaimer

Released under the [MIT License](LICENSE).

This project is built for educational and portfolio demonstration purposes only. It is not a medical device and must not be used for clinical diagnosis.
