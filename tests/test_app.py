import os
import re
import sys
import tempfile
import unittest
from io import BytesIO
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import app as flask_app
from cv_model import predict_xray
from pdf_export import generate_pdf_report
from report_generator import generate_radiology_report


SAMPLE_XRAY = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "samples", "sample_xray.jpg")
)


class PulmoScanTestCase(unittest.TestCase):
    def test_report_generator_templates(self):
        normal_report = generate_radiology_report("NORMAL", 84.2)
        pneumonia_report = generate_radiology_report("PNEUMONIA", 91.7)
        self.assertIn("NORMAL", normal_report)
        self.assertIn("84.2%", normal_report)
        self.assertIn("PNEUMONIA", pneumonia_report)
        self.assertIn("91.7%", pneumonia_report)

    def test_cv_model_and_gradcam_overlay(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            heatmap_path = os.path.join(tmpdir, "heatmap.png")
            result = predict_xray(SAMPLE_XRAY, output_heatmap_path=heatmap_path)

            self.assertIn(result["label"], ("NORMAL", "PNEUMONIA"))
            self.assertEqual(
                result["confidence"],
                max(result["prob_normal"], result["prob_pneumonia"]),
            )
            self.assertTrue(os.path.exists(heatmap_path))

            with Image.open(SAMPLE_XRAY) as src, Image.open(heatmap_path) as cam:
                self.assertEqual(src.size, cam.size)

    def test_pdf_export_handles_special_characters(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = os.path.join(tmpdir, "report.pdf")
            report_text = generate_radiology_report("PNEUMONIA", 89.5)
            report_text += "\nNote: Follow-up < 48h & repeat labs."

            generate_pdf_report(
                image_path=SAMPLE_XRAY,
                finding_label="PNEUMONIA & EFFUSION",
                confidence=89.5,
                report_text=report_text,
                output_pdf_path=pdf_path,
                heatmap_path=SAMPLE_XRAY,
            )

            self.assertTrue(os.path.exists(pdf_path))
            self.assertGreater(os.path.getsize(pdf_path), 1000)

    def test_flask_routes_and_error_handling(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_upload = flask_app.app.config["UPLOAD_FOLDER"]
            orig_report = flask_app.app.config["REPORT_FOLDER"]
            flask_app.app.config["UPLOAD_FOLDER"] = os.path.join(tmpdir, "uploads")
            flask_app.app.config["REPORT_FOLDER"] = os.path.join(tmpdir, "reports")
            os.makedirs(flask_app.app.config["UPLOAD_FOLDER"], exist_ok=True)
            os.makedirs(flask_app.app.config["REPORT_FOLDER"], exist_ok=True)

            try:
                client = flask_app.app.test_client()

                res_home = client.get("/")
                self.assertEqual(res_home.status_code, 200)

                res_health = client.get("/health")
                self.assertEqual(res_health.status_code, 200)
                self.assertEqual(res_health.get_json(), {"status": "ok"})

                res_invalid = client.post(
                    "/analyze",
                    data={"xray_image": (BytesIO(b"not an image"), "bad.txt")},
                    content_type="multipart/form-data",
                )
                self.assertEqual(res_invalid.status_code, 200)
                self.assertIn(b"Invalid file format", res_invalid.data)

                res_corrupt = client.post(
                    "/analyze",
                    data={"xray_image": (BytesIO(b"bad jpeg bytes"), "bad.jpg")},
                    content_type="multipart/form-data",
                )
                self.assertEqual(res_corrupt.status_code, 200)
                self.assertIn(b"Analysis failed", res_corrupt.data)
                self.assertEqual(os.listdir(flask_app.app.config["UPLOAD_FOLDER"]), [])

                res_sample = client.post("/analyze_sample")
                self.assertEqual(res_sample.status_code, 200)
                html = res_sample.data.decode("utf-8")
                self.assertIn("Grad-CAM Activation Heatmap", html)

                match = re.search(r"/download_report/(report_[a-f0-9]+\.pdf)", html)
                self.assertIsNotNone(match)

                with client.get(f"/download_report/{match.group(1)}") as res_pdf:
                    self.assertEqual(res_pdf.status_code, 200)
                    self.assertTrue(res_pdf.data.startswith(b"%PDF"))
            finally:
                flask_app.app.config["UPLOAD_FOLDER"] = orig_upload
                flask_app.app.config["REPORT_FOLDER"] = orig_report


if __name__ == "__main__":
    unittest.main()
