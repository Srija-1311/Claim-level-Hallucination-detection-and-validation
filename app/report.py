"""PDF export of a validation job (reportlab: pure Python, no system libraries needed on Windows)."""

from __future__ import annotations

import io
from xml.sax.saxutils import escape

VERDICT_COLORS = {"supported": "#1a7f37", "contradicted": "#cf222e", "misattributed": "#9a6700",
                  "unverifiable": "#6e7781"}


def job_pdf(job: dict) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=16 * mm,
                            bottomMargin=16 * mm, title=f"Validation report {job['job_id']}")
    ss = getSampleStyleSheet()
    small = ParagraphStyle("small", parent=ss["BodyText"], fontSize=8.5, leading=11)
    body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9.5, leading=12.5)
    story = [Paragraph("Hallucination validation report", ss["Title"]),
             Paragraph(f"Job {escape(job['job_id'])} &middot; {escape(str(job.get('created_at', '')))}", small),
             Spacer(1, 4 * mm)]
    if job.get("prompt"):
        story += [Paragraph("<b>Prompt</b>", body), Paragraph(escape(job["prompt"]), body), Spacer(1, 2 * mm)]
    story += [Paragraph("<b>LLM response</b>", body), Paragraph(escape(job.get("response", "")), body),
              Spacer(1, 4 * mm)]
    s = job.get("summary") or {}
    if s:
        rows = [["Claims", "Hallucinated", "Trust score", "Risk"],
                [s.get("claims"), s.get("hallucinated_claims"), s.get("trust_score"), s.get("risk_level")]]
        t = Table(rows, hAlign="LEFT")
        t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 9), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaeef2")),
                               ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d0d7de"))]))
        story += [t, Spacer(1, 5 * mm)]
    for f in job.get("findings", []):
        color = VERDICT_COLORS.get(f["verdict"], "#000000")
        story.append(Paragraph(f"<font color='{color}'><b>{f['verdict'].upper()}</b></font> &middot; trust "
                               f"{f.get('trust_score')} &middot; domain {escape(str(f.get('domain')))}", body))
        story.append(Paragraph(f"<b>Claim:</b> {escape(f['claim'])}", body))
        story.append(Paragraph(f"<b>Why:</b> {escape(f.get('explanation') or '')}", small))
        if f.get("suggested_correction"):
            story.append(Paragraph(f"<b>Suggested correction:</b> {escape(f['suggested_correction'])}", small))
        for e in (f.get("evidence") or [])[:2]:
            story.append(Paragraph(f"&bull; [{escape(e['relation'])}] {escape(e['document_id'])} "
                                   f"({escape(str(e.get('source_entity')))}): "
                                   f"{escape((e.get('matched_text') or e.get('text') or '')[:260])}", small))
        story.append(Spacer(1, 3.5 * mm))
    mv = job.get("model_versions") or {}
    if mv:
        story.append(Paragraph(f"Models: embedding {escape(str(mv.get('embedding')))}, NLI {escape(str(mv.get('nli')))}, "
                               f"store {escape(str(mv.get('store')))}.", small))
    story.append(Paragraph("Knowledge base: synthetic research data; not actual Foxconn or Apple records.", small))
    doc.build(story)
    return buf.getvalue()
