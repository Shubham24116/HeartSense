"""Privacy-conscious, in-memory PDF reports for HeartSense assessments."""

from io import BytesIO

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def create_assessment_pdf(result, field_titles, value_formatter):
    """Create a downloadable assessment summary without writing patient data to disk."""
    output = BytesIO()
    inputs = result["inputs"]
    with PdfPages(output) as pdf:
        figure, axis = plt.subplots(figsize=(8.27, 11.69))
        axis.set_axis_off()
        axis.text(0.06, 0.96, "HeartSense", fontsize=24, weight="bold", color="#17324d")
        axis.text(
            0.06,
            0.925,
            "Understand Your Heart. Make Informed Decisions.",
            fontsize=10,
            color="#117a78",
        )
        axis.text(0.06, 0.875, "Educational assessment summary", fontsize=16, weight="bold")
        axis.text(0.06, 0.845, f"Created: {result['time']}", fontsize=9, color="#516579")
        axis.text(
            0.06,
            0.79,
            f"Model output: Class {result['class']}",
            fontsize=14,
            weight="bold",
            color="#117a78",
        )
        axis.text(
            0.06,
            0.765,
            f"Model class score: {result['model_score']:.1%} "
            "(not a clinical probability or diagnosis)",
            fontsize=9,
            color="#516579",
        )
        axis.text(0.06, 0.72, "Assessment details", fontsize=12, weight="bold")
        y = 0.69
        for key, value in inputs.items():
            axis.text(0.07, y, field_titles[key], fontsize=9, color="#516579")
            axis.text(0.49, y, value_formatter(key, value), fontsize=9, color="#17324d")
            y -= 0.027
        y -= 0.02
        axis.text(0.06, y, "Top SHAP factors", fontsize=12, weight="bold")
        y -= 0.035
        for factor in result.get("factors", []):
            axis.text(
                0.07,
                y,
                f"{factor['Factor']} — {factor['Direction']}",
                fontsize=8,
                color="#17324d",
            )
            y -= 0.025
        y -= 0.025
        axis.text(0.06, y, "Important", fontsize=12, weight="bold", color="#a04d22")
        y -= 0.03
        warning = (
            "For education only. This machine-learning output cannot confirm or rule out "
            "heart disease, is not a clinical probability, and must not guide treatment. "
            "The model uses a small historical research dataset and is not validated for "
            "healthcare decisions."
        )
        axis.text(0.06, y, warning, fontsize=9, color="#516579", wrap=True, va="top")
        y -= 0.095
        axis.text(
            0.06,
            y,
            "Discuss symptoms and report values with a qualified healthcare professional. "
            "Seek emergency medical help for possible heart attack symptoms.",
            fontsize=9,
            color="#516579",
            wrap=True,
            va="top",
        )
        pdf.savefig(figure, bbox_inches="tight")
        plt.close(figure)
    return output.getvalue()
