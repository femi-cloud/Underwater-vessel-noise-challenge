"""Small reportlab helpers for an A4, one-column, serif write-up (about 3 cm margins, 10.5 pt)."""
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

W, H = A4
MARGIN = 2.8 * cm
TEXT_W = W - 2 * MARGIN

BODY = ParagraphStyle("body", fontName="Times-Roman", fontSize=10.5, leading=12.6, alignment=TA_JUSTIFY, spaceAfter=5)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8.5, leading=10)
CAP = ParagraphStyle("cap", parent=BODY, fontSize=8.8, leading=10.4, spaceBefore=2, spaceAfter=9)
H1 = ParagraphStyle("h1", fontName="Times-Bold", fontSize=12.5, leading=15, spaceBefore=9, spaceAfter=4, textColor=colors.black)
H2 = ParagraphStyle("h2", fontName="Times-Bold", fontSize=10.8, leading=13, spaceBefore=6, spaceAfter=3, textColor=colors.black)
TITLE = ParagraphStyle("title", fontName="Times-Bold", fontSize=15.5, leading=19, alignment=TA_CENTER, spaceAfter=4)
SUB = ParagraphStyle("sub", parent=BODY, alignment=TA_CENTER, fontSize=10, spaceAfter=10)
CELL = ParagraphStyle("cell", fontName="Times-Roman", fontSize=8.3, leading=9.6)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Times-Bold")


def p(text, style=BODY):
    return Paragraph(text, style)


def fig(path, caption, width=TEXT_W):
    from PIL import Image as PImage
    with PImage.open(path) as im:
        w, h = im.size
    img = Image(str(path), width=width, height=width * h / w)
    return KeepTogether([img, Paragraph(caption, CAP)])


def table(rows, col_widths=None, caption=None, header=True):
    data = [[Paragraph(str(c), CELLB if (header and i == 0) else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=col_widths, hAlign="CENTER", repeatRows=1 if header else 0)
    t.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.2),
    ]))
    items = []
    if caption:
        items.append(Paragraph(caption, CAP))
    items.append(t)
    items.append(Spacer(1, 6))
    return KeepTogether(items)


def build(path, story):
    def on_page(c, doc):
        c.saveState()
        c.setFont("Times-Roman", 8.5)
        c.drawCentredString(W / 2, 1.5 * cm, str(doc.page))
        c.restoreState()
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=2.5 * cm, bottomMargin=2.4 * cm, title="Underwater vessel noise write-up")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)


__all__ = ["p", "fig", "table", "build", "H1", "H2", "TITLE", "SUB", "BODY", "SMALL", "CAP", "TEXT_W", "PageBreak", "Spacer", "cm"]
