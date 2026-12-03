import os
import sys
import shutil
from xml.sax.saxutils import escape

sys.path.append(r'C:\EEG_SmartHome\scratch')

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, KeepTogether, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch

from viva_part1 import SECTIONS_PART1
from viva_part2 import SECTIONS_PART2
from viva_part3 import SECTIONS_PART3
from viva_part4 import SECTIONS_PART4

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super(NumberedCanvas, self).__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super(NumberedCanvas, self).showPage()
        super(NumberedCanvas, self).save()

    def draw_page_decorations(self, page_count):
        if self._pageNumber > 1:
            self.saveState()
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#4a5568"))
            # Running Header
            self.drawString(54, 755, "NeuroHome: Assistive BCI Smart-Home Controller — Viva Voce Preparation Guide")
            self.setStrokeColor(colors.HexColor("#cbd5e0"))
            self.setLineWidth(0.5)
            self.line(54, 747, 558, 747)
            
            # Running Footer
            self.line(54, 45, 558, 45)
            self.drawString(54, 32, "Multimodal BCI Project | Complete 320 Question & Answer Defense Manual")
            page_text = f"Page {self._pageNumber} of {page_count}"
            self.drawRightString(558, 32, page_text)
            self.restoreState()

def clean_text(text):
    if not text:
        return ""
    # Escape xml entities for ReportLab Paragraph
    # First replace existing &amp; to & then escape
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # Replace any weird apostrophe / quote characters
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return text

def build_pdf(filename):
    doc = SimpleDocTemplate(
        filename,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()

    # Custom Color Palette (Pastel Green theme)
    PRIMARY = colors.HexColor("#1b4332")     # Dark Forest Green
    SECONDARY = colors.HexColor("#2d6a4f")   # Deep Green Accent
    ACCENT = colors.HexColor("#40916c")      # Medium Mint Green
    BG_LIGHT = colors.HexColor("#e8f5e9")    # Very light pastel green
    BG_CARD = colors.HexColor("#f0fdf4")     # Off-white green card bg
    TEXT_DARK = colors.HexColor("#1f2937")   # Deep Slate Gray for text
    TEXT_MUTED = colors.HexColor("#4b5563")  # Muted Gray
    BORDER_LIGHT = colors.HexColor("#a7f3d0")

    # Typography styles
    title_style = ParagraphStyle(
        'CoverTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=24,
        leading=30,
        textColor=PRIMARY,
        alignment=1, # Center
        spaceAfter=10
    )

    subtitle_style = ParagraphStyle(
        'CoverSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=12,
        leading=16,
        textColor=SECONDARY,
        alignment=1,
        spaceAfter=25
    )

    meta_style = ParagraphStyle(
        'CoverMeta',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=TEXT_MUTED,
        alignment=1
    )

    sec_heading_style = ParagraphStyle(
        'SectionHeading',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=18,
        textColor=PRIMARY,
        spaceBefore=14,
        spaceAfter=8,
        keepWithNext=True
    )

    q_style = ParagraphStyle(
        'QuestionStyle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=14,
        textColor=PRIMARY,
        spaceBefore=8,
        spaceAfter=3,
        keepWithNext=True
    )

    a_style = ParagraphStyle(
        'AnswerStyle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.2,
        leading=13.5,
        textColor=TEXT_DARK,
        spaceAfter=8
    )

    note_style = ParagraphStyle(
        'NoteStyle',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=8.5,
        leading=12,
        textColor=SECONDARY
    )

    elements = []

    # ==================== COVER / HEADER BANNER ====================
    elements.append(Spacer(1, 20))
    elements.append(Paragraph("NEUROHOME", title_style))
    elements.append(Paragraph("Multimodal Brain-Computer Interface (BCI) &amp; Assistive Smart-Home Controller", subtitle_style))
    elements.append(HRFlowable(width="100%", thickness=1.5, color=SECONDARY, spaceBefore=0, spaceAfter=15))

    # Summary Box
    summary_html = """
    <b>EXHAUSTIVE PROJECT REVIEW &amp; VIVA VOCE DEFENSE MANUAL</b><br/>
    <b>Coverage:</b> 320 Technical Questions &amp; Detailed Answers across 19 Core Engineering Domains<br/>
    <b>Project Stack:</b> Python 3.13 | PyTorch | FastAPI | Uvicorn | Web Audio/Speech API | ESP32 Hardware Abstraction Layer<br/>
    <b>Target Audience:</b> Engineering Examination Committee, Reviewers, Technical Evaluators &amp; Viva Voce Examiners<br/>
    <b>Key Paradigm:</b> Non-Invasive P300 ERP (PyraConvTNet, 94.8% Acc) + Imagined Speech + Thought-to-Image + Voice Backup
    """
    summary_p = Paragraph(summary_html, ParagraphStyle('SummaryBoxText', parent=styles['Normal'], fontName='Helvetica', fontSize=9, leading=14, textColor=TEXT_DARK))
    summary_table = Table([[summary_p]], colWidths=[500])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), BG_CARD),
        ('BOX', (0,0), (-1,-1), 1, BORDER_LIGHT),
        ('TOPPADDING', (0,0), (-1,-1), 10),
        ('BOTTOMPADDING', (0,0), (-1,-1), 10),
        ('LEFTPADDING', (0,0), (-1,-1), 14),
        ('RIGHTPADDING', (0,0), (-1,-1), 14),
    ]))
    elements.append(summary_table)
    elements.append(Spacer(1, 15))

    # Architecture Overview Callout
    arch_html = """
    <b>NEUROHOME COMPLETE WORKFLOW AT A GLANCE:</b><br/>
    <b>1. Neural Input:</b> Scalp EEG electrodes capture event-related potentials (P300 positive deflection at 300-450ms).<br/>
    <b>2. Signal Processing:</b> 0.5-30 Hz bandpass Butterworth filter + 50 Hz notch filter + artifact thresholding.<br/>
    <b>3. Deep Learning:</b> <i>PyraConvTNet</i> (Spatial CNN + Feature Pyramid Multi-Scale Pooling + Temporal Convolutional Network).<br/>
    <b>4. Safety &amp; Guardrails:</b> Real-time confidence calibration. If confidence &lt; 70%, command is labeled <b>UNCERTAIN</b> and blocked. 5-second cancel grace period with speech feedback.<br/>
    <b>5. Hierarchical 2-Stage Actuation:</b> Stage 1 selects Appliance (AC, Light, TV, Door, Speaker, Help); Stage 2 selects Parameters (e.g. AC 22&deg;C, TV Volume, Door Lock/Unlock).<br/>
    <b>6. Hardware Abstraction Layer (HAL):</b> Dispatches structured serial packets to physical <b>ESP32 microcontroller</b> triggering 5V isolated relays, or executes instant <b>Software Simulation Mode</b> for offline evaluation.
    """
    arch_p = Paragraph(arch_html, ParagraphStyle('ArchText', parent=styles['Normal'], fontName='Helvetica', fontSize=8.5, leading=13, textColor=TEXT_DARK))
    arch_table = Table([[arch_p]], colWidths=[500])
    arch_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), BG_LIGHT),
        ('BOX', (0,0), (-1,-1), 1, ACCENT),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('LEFTPADDING', (0,0), (-1,-1), 12),
        ('RIGHTPADDING', (0,0), (-1,-1), 12),
    ]))
    elements.append(arch_table)
    elements.append(Spacer(1, 15))

    # Table of Contents
    all_sections = SECTIONS_PART1 + SECTIONS_PART2 + SECTIONS_PART3 + SECTIONS_PART4
    toc_data = [["Section", "Domain / Module Title", "Questions", "Coverage Scope"]]
    total_q = 0
    for s in all_sections:
        count = len(s['qa'])
        total_q += count
        s_title_clean = s['section_title']
        if ". " in s_title_clean:
            s_title_clean = s_title_clean.split(". ", 1)[1]
        toc_data.append([
            f"Sec {s['section_id']}",
            s_title_clean[:38],
            f"{count} Qs",
            f"Total: {total_q}"
        ])

    toc_table = Table(toc_data, colWidths=[45, 260, 60, 135])
    toc_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), PRIMARY),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,0), 8),
        ('BOTTOMPADDING', (0,0), (-1,0), 4),
        ('TOPPADDING', (0,0), (-1,0), 4),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('ALIGN', (2,0), (3,-1), 'CENTER'),
        ('FONTNAME', (0,1), (-1,-1), 'Helvetica'),
        ('FONTSIZE', (0,1), (-1,-1), 7.5),
        ('BOTTOMPADDING', (0,1), (-1,-1), 2.5),
        ('TOPPADDING', (0,1), (-1,-1), 2.5),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#d1d5db")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#f9fafb")]),
    ]))
    elements.append(toc_table)
    elements.append(PageBreak())

    # ==================== QUESTIONS & ANSWERS LOOP ====================
    global_q_index = 1
    for s_idx, s in enumerate(all_sections):
        # Section Header Banner
        sec_title = s['section_title']
        sec_banner = [
            [Paragraph(f"<b>SECTION {s['section_id']}: {sec_title.upper()}</b>", ParagraphStyle(
                'SecBannerText',
                parent=styles['Normal'],
                fontName='Helvetica-Bold',
                fontSize=11,
                leading=14,
                textColor=colors.white
            ))]
        ]
        sec_banner_table = Table(sec_banner, colWidths=[500])
        sec_banner_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), PRIMARY if s['section_id'] != 19 else colors.HexColor("#7f1d1d")),
            ('TOPPADDING', (0,0), (-1,-1), 5),
            ('BOTTOMPADDING', (0,0), (-1,-1), 5),
            ('LEFTPADDING', (0,0), (-1,-1), 10),
            ('RIGHTPADDING', (0,0), (-1,-1), 10),
        ]))
        
        elements.append(Spacer(1, 10))
        elements.append(sec_banner_table)
        elements.append(Spacer(1, 6))

        for q_text, a_text in s['qa']:
            q_clean = clean_text(q_text)
            a_clean = clean_text(a_text)
            
            # Format Question
            q_para = Paragraph(f"<b>Q{global_q_index}. {q_clean}</b>", q_style)
            a_para = Paragraph(f"<b>Answer:</b> {a_clean}", a_style)
            
            # If Section 19 (Challenging Reviewer Questions), wrap in special styled box
            if s['section_id'] == 19:
                item_table = Table([[q_para], [a_para]], colWidths=[500])
                item_table.setStyle(TableStyle([
                    ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#fff7ed")),
                    ('BOX', (0,0), (-1,-1), 0.8, colors.HexColor("#fdba74")),
                    ('LEFTPADDING', (0,0), (-1,-1), 10),
                    ('RIGHTPADDING', (0,0), (-1,-1), 10),
                    ('TOPPADDING', (0,0), (-1,-1), 6),
                    ('BOTTOMPADDING', (0,0), (-1,-1), 6),
                ]))
                elements.append(KeepTogether([item_table, Spacer(1, 6)]))
            else:
                elements.append(KeepTogether([q_para, a_para, Spacer(1, 3)]))
            
            global_q_index += 1

    # Final Summary Sign-off Box
    elements.append(Spacer(1, 15))
    signoff_html = """
    <b>EXAMINATION &amp; VIVA READINESS SUMMARY:</b><br/>
    You have mastered all 320 questions covering Neuroscience fundamentals, P300 Oddball paradigms, Deep Learning architectures (PyraConvTNet, TCN, Conformer), Embedded Hardware Abstraction, Cloud/Local deployment, Fail-Safe engineering, and academic defense rebuttals. Confidently demonstrate the 2-stage P300 workflow with safety telemetry during the review!
    """
    signoff_p = Paragraph(signoff_html, ParagraphStyle('SignoffText', parent=styles['Normal'], fontName='Helvetica', fontSize=8.5, leading=13, textColor=PRIMARY))
    signoff_table = Table([[signoff_p]], colWidths=[500])
    signoff_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), BG_CARD),
        ('BOX', (0,0), (-1,-1), 1.2, SECONDARY),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('LEFTPADDING', (0,0), (-1,-1), 12),
        ('RIGHTPADDING', (0,0), (-1,-1), 12),
    ]))
    elements.append(KeepTogether([signoff_table]))

    print(f"Compiling document with {len(elements)} flowables into {filename}...")
    doc.build(elements, canvasmaker=NumberedCanvas)
    print("Compilation complete!")

if __name__ == '__main__':
    out_pdf = r"C:\EEG_SmartHome\NeuroHome_Comprehensive_Viva_Guide.pdf"
    build_pdf(out_pdf)
    
    # Also copy to artifacts dir
    artifact_dir = r"C:\Users\jesmi\.gemini\antigravity\brain\b9b12dae-6b47-480a-8373-ff2eb02fdfde"
    artifact_pdf = os.path.join(artifact_dir, "NeuroHome_Comprehensive_Viva_Guide.pdf")
    shutil.copyfile(out_pdf, artifact_pdf)
    print(f"Copied to artifact directory: {artifact_pdf}")
    print(f"File size: {os.path.getsize(out_pdf)} bytes")
