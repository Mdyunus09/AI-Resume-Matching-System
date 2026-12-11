
import csv
import io
import os
import uuid
from pathlib import Path

import pymupdf
from flask import (
    Flask, render_template, request,
    session, make_response
)
from werkzeug.utils import secure_filename

from recommender import analyze_resume


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY", "dev-only-change-this-secret"
)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

MAX_FILE_SIZE = 10 * 1024 * 1024

# Temporary in-memory storage for the latest report.
# Results are cleared when the server restarts.
REPORTS = {}


def allowed_file(filename):
    return Path(filename).suffix.lower() == ".pdf"


def extract_pdf_text(file_path):
    pages = []

    with pymupdf.open(file_path) as pdf:
        for page in pdf:
            pages.append(page.get_text())

    return "\n".join(pages).strip()


@app.route("/", methods=["GET", "POST"])
def home():
    results = []
    error = None
    job_title = ""
    job_description = ""

    if request.method == "POST":
        job_title = request.form.get("job_title", "").strip()
        job_description = request.form.get(
            "job_description", ""
        ).strip()

        files = [
            f for f in request.files.getlist("resumes")
            if f and f.filename
        ]

        if not job_title or not job_description:
            error = "Enter the job title and description."

        elif not files:
            error = "Upload at least one PDF resume."

        else:
            for file in files:
                if not allowed_file(file.filename):
                    continue

                filename = secure_filename(file.filename) or "resume.pdf"
                file_path = UPLOAD_FOLDER / f"{uuid.uuid4().hex}.pdf"

                try:
                    file.save(file_path)

                    if file_path.stat().st_size > MAX_FILE_SIZE:
                        continue

                    resume_text = extract_pdf_text(file_path)

                    if not resume_text:
                        continue

                    analysis = analyze_resume(
                        resume_text, job_description
                    )

                    results.append({
                        "filename": filename,
                        "score": analysis["score"],
                        "resume_skills": analysis["resume_skills"],
                        "matched_skills": analysis["matched_skills"],
                        "missing_skills": analysis["missing_skills"]
                    })

                except (pymupdf.FileDataError, RuntimeError, OSError):
                    app.logger.exception("PDF processing failed")

                finally:
                    if file_path.exists():
                        try:
                            file_path.unlink()
                        except OSError:
                            app.logger.warning("Temporary file cleanup failed")

            results.sort(
                key=lambda item: item["score"],
                reverse=True
            )

            if not results and not error:
                error = "No readable text-based PDF resumes were processed."

            if results:
                report_id = uuid.uuid4().hex
                REPORTS[report_id] = {
                    "job_title": job_title,
                    "results": results
                }
                session["report_id"] = report_id

    # Only show results from the current browser session.
    report_id = session.get("report_id")
    report = REPORTS.get(report_id) if report_id else None

    if request.method == "GET" and report:
        results = report["results"]
        job_title = report["job_title"]

    dashboard = {
        "total": len(results),
        "average": round(
            sum(r["score"] for r in results) / len(results), 2
        ) if results else 0,
        "high_matches": sum(
            1 for r in results if r["score"] >= 70
        ),
        "skill_counts": {}
    }

    for result in results:
        for skill in result["matched_skills"]:
            dashboard["skill_counts"][skill] = (
                dashboard["skill_counts"].get(skill, 0) + 1
            )

    dashboard["top_skills"] = sorted(
        dashboard["skill_counts"].items(),
        key=lambda item: item[1],
        reverse=True
    )[:8]

    return render_template(
        "index.html",
        results=results,
        error=error,
        job_title=job_title,
        job_description=job_description,
        dashboard=dashboard
    )


@app.route("/download-csv")
def download_csv():
    report_id = session.get("report_id")
    report = REPORTS.get(report_id) if report_id else None

    if not report:
        return "No report available. Analyze resumes first.", 404

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "Rank",
        "Resume Filename",
        "Similarity Score (%)",
        "Detected Skills",
        "Matched Skills",
        "Missing Skills"
    ])

    for rank, result in enumerate(report["results"], start=1):
        writer.writerow([
            rank,
            result["filename"],
            result["score"],
            ", ".join(result["resume_skills"]),
            ", ".join(result["matched_skills"]),
            ", ".join(result["missing_skills"])
        ])

    response = make_response("\ufeff" + output.getvalue())
    response.headers["Content-Type"] = "text/csv; charset=utf-8"
    response.headers["Content-Disposition"] = (
        'attachment; filename="resume_matching_report.csv"'
    )

    return response


@app.errorhandler(413)
def file_too_large(error):
    return render_template(
        "index.html",
        results=[],
        error="Upload is too large. Please use smaller PDF files.",
        job_title="",
        job_description="",
        dashboard={
            "total": 0,
            "average": 0,
            "high_matches": 0,
            "top_skills": []
        }
    ), 413


if __name__ == "__main__":
    app.run(debug=True)
