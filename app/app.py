"""Flask web application adapting the Medora theme into a clean clinical respiratory screening site."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from app.components.inference_service import (
    get_public_demo_samples,
    resolve_safe_test_sample,
    run_clinical_screening,
)


ALLOWED_EXTENSIONS = {".dcm", ".jpg", ".jpeg", ".png"}

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static",
)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB upload limit


@app.context_processor
def inject_globals():
    return {
        "brand_name": "Medora PulmoCare",
        "active_path": request.path,
    }


@app.route("/")
def index():
    samples = get_public_demo_samples("official", limit=4)
    return render_template("index.html", samples=samples)


@app.route("/about")
def about_page():
    return render_template("about.html")


@app.route("/services")
def services_page():
    return render_template("services.html")


@app.route("/departments")
def departments_page():
    return render_template("departments.html")


@app.route("/screening")
@app.route("/predict")
def screening_page():
    samples = get_public_demo_samples("official", limit=6)
    return render_template("predict.html", samples=samples)


@app.route("/contact")
def contact_page():
    return render_template("contact.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    sample_id = request.form.get("sample_id", "").strip()
    uploaded = request.files.get("cxr_file")

    age_raw = request.form.get("age", "").strip()
    sex_raw = request.form.get("sex", "Unknown").strip() or "Unknown"
    smoke_raw = request.form.get("smoke", "Unknown").strip() or "Unknown"
    pack_raw = request.form.get("smoke_packyears", "").strip()

    try:
        age_val = float(age_raw) if age_raw else None
    except ValueError:
        return jsonify({"error": "Please enter a valid numeric age."}), 400
    if age_val is not None and (age_val <= 0 or age_val > 120):
        return jsonify({"error": "Age must be between 1 and 120 years."}), 400

    try:
        pack_val = float(pack_raw) if pack_raw else None
    except ValueError:
        return jsonify({"error": "Pack-years must be a valid number."}), 400
    if pack_val is not None and pack_val < 0:
        return jsonify({"error": "Pack-years cannot be negative."}), 400

    metadata = {
        "age": age_val,
        "sex": sex_raw,
        "smoke": smoke_raw,
        "smoke_packyears": pack_val,
        "age_missing": 1 if age_val is None else 0,
        "sex_missing": 1 if sex_raw == "Unknown" else 0,
        "smoke_missing": 1 if smoke_raw == "Unknown" else 0,
        "smoke_packyears_missing": 1 if pack_val is None else 0,
    }

    temp_path: Path | None = None
    source_label = "Sample Chest Radiograph"

    try:
        if uploaded and uploaded.filename:
            safe_name = secure_filename(uploaded.filename)
            ext = Path(safe_name).suffix.lower()
            if ext not in ALLOWED_EXTENSIONS:
                return (
                    jsonify(
                        {
                            "error": "Unsupported file format. Please upload a .dcm, .jpg, .jpeg, or .png radiograph."
                        }
                    ),
                    400,
                )
            fd, tmp_str = tempfile.mkstemp(suffix=ext)
            os.close(fd)
            temp_path = Path(tmp_str)
            uploaded.save(temp_path)
            image_path = temp_path
            source_label = f"Uploaded Radiograph ({safe_name})"
        elif sample_id:
            image_path, _row = resolve_safe_test_sample(sample_id, suite="official")
            source_label = "Sample Radiograph"
        else:
            return (
                jsonify({"error": "Please upload a chest X-ray image or choose a sample radiograph."}),
                400,
            )

        result = run_clinical_screening(image_path=image_path, metadata=metadata)
        result["source_label"] = source_label
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Unable to complete screening: {exc}"}), 500
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)


@app.route("/api/contact", methods=["POST"])
def api_contact():
    return jsonify({"status": "ok", "message": "Thank you. Our clinical support team will respond shortly."})


@app.errorhandler(404)
def page_not_found(_e):
    return render_template("404.html"), 404


def main() -> None:
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)


if __name__ == "__main__":
    main()
