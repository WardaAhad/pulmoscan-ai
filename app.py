import os
import uuid
import shutil
from flask import Flask, render_template, request, send_from_directory, jsonify
from cv_model import predict_xray
from report_generator import generate_radiology_report
from pdf_export import generate_pdf_report

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = os.path.join(app.root_path, 'static', 'uploads')
REPORT_FOLDER = os.path.join(app.root_path, 'static', 'reports')
SAMPLE_XRAY_PATH = os.path.join(app.root_path, 'samples', 'sample_xray.jpg')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['REPORT_FOLDER'] = REPORT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB limit

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def _run_analysis(file_path, image_filename, unique_id):
    """Runs CV inference, Grad-CAM generation, report generation, and PDF export."""
    heatmap_filename = f"heatmap_{unique_id}.png"
    heatmap_path = os.path.join(app.config['UPLOAD_FOLDER'], heatmap_filename)
    pdf_filename = f"report_{unique_id[:8]}.pdf"
    pdf_path = os.path.join(app.config['REPORT_FOLDER'], pdf_filename)

    try:
        cv_res = predict_xray(file_path, output_heatmap_path=heatmap_path)
        label = cv_res['label']
        confidence = cv_res['confidence']

        report_text = generate_radiology_report(label, confidence)

        generate_pdf_report(
            image_path=file_path,
            finding_label=label,
            confidence=confidence,
            report_text=report_text,
            output_pdf_path=pdf_path,
            heatmap_path=heatmap_path
        )

        return {
            "label": label,
            "confidence": confidence,
            "prob_normal": cv_res['prob_normal'],
            "prob_pneumonia": cv_res['prob_pneumonia'],
            "is_custom_trained": cv_res.get('is_custom_trained', False),
            "report": report_text,
            "image_filename": image_filename,
            "heatmap_filename": heatmap_filename,
            "pdf_filename": pdf_filename
        }
    except Exception:
        for orphan in (file_path, heatmap_path, pdf_path):
            if orphan and os.path.exists(orphan):
                try:
                    os.remove(orphan)
                except OSError:
                    pass
        raise

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', result=None)

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'xray_image' not in request.files:
        return render_template('index.html', error="No image file provided in request.")

    file = request.files['xray_image']
    if file.filename == '':
        return render_template('index.html', error="No selected file.")

    if not allowed_file(file.filename):
        return render_template('index.html', error="Invalid file format. Please upload PNG, JPG, or JPEG images.")

    ext = file.filename.rsplit('.', 1)[1].lower()
    unique_id = uuid.uuid4().hex
    image_filename = f"{unique_id}.{ext}"
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], image_filename)

    try:
        file.save(file_path)
        result_data = _run_analysis(file_path, image_filename, unique_id)
        return render_template('index.html', result=result_data)
    except Exception as e:
        app.logger.error(f"Error during analysis pipeline: {e}")
        return render_template('index.html', error=f"Analysis failed: {str(e)}")

@app.route('/analyze_sample', methods=['POST'])
def analyze_sample():
    if not os.path.exists(SAMPLE_XRAY_PATH):
        return render_template('index.html', error="Sample X-ray image not found in samples/ directory.")

    unique_id = uuid.uuid4().hex
    image_filename = f"{unique_id}.jpg"
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], image_filename)

    try:
        shutil.copy2(SAMPLE_XRAY_PATH, file_path)
        result_data = _run_analysis(file_path, image_filename, unique_id)
        return render_template('index.html', result=result_data)
    except Exception as e:
        app.logger.error(f"Error during sample analysis pipeline: {e}")
        return render_template('index.html', error=f"Sample analysis failed: {str(e)}")

@app.route('/download_report/<filename>', methods=['GET'])
def download_report(filename):
    return send_from_directory(app.config['REPORT_FOLDER'], filename, as_attachment=True)

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok"}), 200

if __name__ == '__main__':
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    print("PulmoScan server running at http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=debug_mode)
