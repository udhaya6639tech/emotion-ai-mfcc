"""PDF report generator for individual Speech Emotion Recognition analyses."""

import os
from typing import Any, Dict

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_pdf_report(analysis: Dict[str, Any], output_path: str) -> str:
    """Create a formatted PDF report for a single speech emotion analysis record."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleStyle",
        parent=styles["Heading1"],
        fontSize=20,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "SubtitleStyle",
        parent=styles["Normal"],
        fontSize=11,
        textColor=colors.HexColor("#6366F1"),
        spaceAfter=16,
    )
    section_style = ParagraphStyle(
        "SectionStyle",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=12,
        spaceAfter=6,
    )
    note_style = ParagraphStyle(
        "NoteStyle",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#475569"),
        spaceBefore=6,
    )

    elements = []
    elements.append(Paragraph("EMOTION AI – Speech Emotion Recognition Report", title_style))
    elements.append(
        Paragraph("AI-Powered Speech Emotion Recognition System (MFCC Feature Extraction)", subtitle_style)
    )

    # Metadata summary table
    meta_rows = [
        ["Analysis ID", f"#{analysis['id']} ({analysis['analysis_uid']})"],
        ["Audio Filename", str(analysis["audio_filename"])],
        ["Input Source", str(analysis.get("source_type", "upload")).capitalize()],
        ["Analysis Date & Time", str(analysis["created_at"])],
        ["Audio Duration", f"{analysis['audio_duration']} seconds"],
        ["Trained Model", f"{analysis['model_name']} (v{analysis['model_version']})"],
        ["Predicted Emotion", str(analysis["predicted_emotion"])],
        ["Model Confidence", f"{analysis['confidence']}%"],
    ]
    meta_table = Table(meta_rows, colWidths=[2.2 * inch, 4.6 * inch])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(meta_table)
    elements.append(
        Paragraph(
            "Note: Confidence reflects acoustic pattern similarity in the trained ML model, "
            "not certainty about a speaker's actual internal feelings.",
            note_style,
        )
    )

    # Emotion Probability Distribution
    elements.append(Paragraph("Emotion Probability Distribution", section_style))
    prob_rows = [["Emotion Class", "Probability (%)"]]
    probabilities = analysis.get("probabilities", {})
    for emo, val in sorted(probabilities.items(), key=lambda x: x[1], reverse=True):
        prob_rows.append([emo, f"{val:.2f}%"])

    prob_table = Table(prob_rows, colWidths=[3.4 * inch, 3.4 * inch])
    prob_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4F46E5")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(prob_table)

    # Extracted Audio Features
    elements.append(Paragraph("Extracted Acoustic & MFCC Features", section_style))
    features = analysis.get("features", {})
    feat_rows = [["Acoustic Feature", "Measured Value"]]
    for k, v in features.items():
        feat_rows.append([str(k).replace("_", " ").title(), str(v)])

    feat_table = Table(feat_rows, colWidths=[3.4 * inch, 3.4 * inch])
    feat_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(feat_table)
    elements.append(Spacer(1, 12))

    doc.build(elements)
    return output_path
