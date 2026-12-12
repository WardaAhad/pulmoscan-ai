import os
from datetime import datetime
from xml.sax.saxutils import escape
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

_SECTION_HEADERS = (
    "CHEST RADIOGRAPH PRELIMINARY FINDINGS",
    "IMPRESSION",
    "RECOMMENDATIONS",
    "CLINICAL DISCLAIMER",
)

def _is_section_heading(line_str):
    upper = line_str.upper()
    if upper in _SECTION_HEADERS or any(upper.startswith(f"{i}. {h}") for i, h in enumerate(_SECTION_HEADERS, 1)):
        return True
    if line_str.isupper() and len(line_str) <= 60:
        return True
    return line_str.endswith(":") and len(line_str) <= 60

def generate_pdf_report(image_path, finding_label, confidence, report_text, output_pdf_path, heatmap_path=None):
    """
    Generates a professional, downloadable PDF radiology report featuring side-by-side
    original radiograph and Grad-CAM pathology visual heatmap.
    """
    out_dir = os.path.dirname(output_pdf_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    doc = SimpleDocTemplate(
        output_pdf_path,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()

    # Custom Color Palette
    primary_color = colors.HexColor("#0F172A")    # Dark Slate
    accent_color = colors.HexColor("#2563EB")     # Medical Blue
    alert_color = colors.HexColor("#DC2626")      # Red for Pneumonia
    normal_color = colors.HexColor("#16A34A")     # Green for Normal
    bg_light = colors.HexColor("#F8FAFC")         # Light Slate BG

    badge_color = alert_color if finding_label.upper() == "PNEUMONIA" else normal_color

    # Custom Paragraph Styles
    title_style = ParagraphStyle(
        'ReportTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=primary_color
    )

    subtitle_style = ParagraphStyle(
        'ReportSubTitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#64748B")
    )

    badge_style = ParagraphStyle(
        'BadgeStyle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=13,
        leading=16,
        textColor=badge_color
    )

    heading_style = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=15,
        textColor=accent_color,
        spaceBefore=8,
        spaceAfter=3
    )

    body_style = ParagraphStyle(
        'ReportBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#334155")
    )

    img_label_style = ParagraphStyle(
        'ImgLabel',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9,
        leading=11,
        alignment=1, # Center
        textColor=colors.HexColor("#1E293B")
    )

    disclaimer_style = ParagraphStyle(
        'DisclaimerBody',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#475569")
    )

    story = []

    # 1. Header Section
    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    header_data = [
        [
            Paragraph("<b>PulmoScan AI</b><br/><font size=8 color='#64748B'>DenseNet-121 Architecture &amp; Grad-CAM Analysis</font>", title_style),
            Paragraph(f"<b>Report ID:</b> PS-{datetime.now().strftime('%Y%m%d-%H%M')}<br/><b>Generated:</b> {timestamp_str}", subtitle_style)
        ]
    ]
    header_table = Table(header_data, colWidths=[340, 200])
    header_table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('ALIGN', (1,0), (1,0), 'RIGHT'),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=1.5, color=accent_color, spaceBefore=0, spaceAfter=10))

    # 2. Key Findings Summary Box
    safe_label = escape(finding_label.upper())
    summary_data = [
        [
            Paragraph("<b>DETECTION RESULT:</b>", body_style),
            Paragraph(f"<b>{safe_label}</b> (DenseNet-121 Confidence: {confidence}%)", badge_style)
        ]
    ]
    summary_table = Table(summary_data, colWidths=[160, 380])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), bg_light),
        ('PADDING', (0,0), (-1,-1), 8),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#CBD5E1")),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 10))

    # 3. Side-by-Side Images (Original X-Ray + Grad-CAM Heatmap)
    img_cells = []
    if image_path and os.path.exists(image_path):
        try:
            orig_img_el = RLImage(image_path, width=160, height=160, kind='proportional')
            img_cells.append([orig_img_el, Paragraph("<b>Original Radiograph</b>", img_label_style)])
        except Exception as e:
            print(f"[pdf_export] Failed to load original image: {e}")

    if heatmap_path and os.path.exists(heatmap_path):
        try:
            cam_img_el = RLImage(heatmap_path, width=160, height=160, kind='proportional')
            img_cells.append([cam_img_el, Paragraph("<b>Grad-CAM Infection Heatmap</b>", img_label_style)])
        except Exception as e:
            print(f"[pdf_export] Failed to load heatmap image: {e}")

    if len(img_cells) == 2:
        img_table_data = [
            [img_cells[0][0], img_cells[1][0]],
            [img_cells[0][1], img_cells[1][1]]
        ]
        images_table = Table(img_table_data, colWidths=[260, 260])
        images_table.setStyle(TableStyle([
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('PADDING', (0,0), (-1,-1), 4),
        ]))
        story.append(images_table)
        story.append(Spacer(1, 10))
    elif len(img_cells) == 1:
        img_table_data = [[img_cells[0][0]], [img_cells[0][1]]]
        images_table = Table(img_table_data, colWidths=[520])
        images_table.setStyle(TableStyle([
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ]))
        story.append(images_table)
        story.append(Spacer(1, 10))

    # 4. Process Written Report Text
    for line in report_text.split("\n"):
        line_str = line.strip()
        if not line_str:
            continue
        safe_line = escape(line_str)
        if _is_section_heading(line_str):
            story.append(Paragraph(f"<b>{safe_line}</b>", heading_style))
        else:
            story.append(Paragraph(safe_line, body_style))

    story.append(Spacer(1, 12))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#94A3B8"), spaceBefore=3, spaceAfter=8))

    # 5. Medical Disclaimer Box
    disclaimer_text = (
        "<b>CLINICAL DISCLAIMER:</b> PulmoScan AI (DenseNet-121 + Grad-CAM) is an automated decision-support tool. "
        "The heatmap visualization represents neural network attention regions. "
        "This report is generated for preliminary screening and must be validated by a licensed physician or radiologist."
    )
    disclaimer_table = Table([[Paragraph(disclaimer_text, disclaimer_style)]], colWidths=[540])
    disclaimer_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#FEF2F2") if finding_label.upper() == "PNEUMONIA" else colors.HexColor("#F0FDF4")),
        ('PADDING', (0,0), (-1,-1), 6),
        ('BOX', (0,0), (-1,-1), 1, alert_color if finding_label.upper() == "PNEUMONIA" else normal_color),
    ]))
    story.append(disclaimer_table)

    # Build Document
    doc.build(story)
    return output_pdf_path
