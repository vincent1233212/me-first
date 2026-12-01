import os

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("slides", exist_ok=True)

NAVY = RGBColor(0x1F, 0x38, 0x64)
TEAL = RGBColor(0x2A, 0x9D, 0x8F)
ORANGE = RGBColor(0xE7, 0x6F, 0x51)
GREY = RGBColor(0x33, 0x33, 0x33)
MIDGREY = RGBColor(0x77, 0x77, 0x77)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT = RGBColor(0xF2, 0xF4, 0xF7)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def footer(slide, n):
    box = slide.shapes.add_textbox(Inches(0.6), Inches(7.08), Inches(6), Inches(0.25))
    p = box.text_frame.paragraphs[0]
    p.text = "Crash-warning trees  ·  final results"
    p.font.size = Pt(9)
    p.font.color.rgb = MIDGREY

    box = slide.shapes.add_textbox(Inches(12.2), Inches(7.08), Inches(0.6), Inches(0.25))
    p = box.text_frame.paragraphs[0]
    p.text = str(n)
    p.alignment = PP_ALIGN.RIGHT
    p.font.size = Pt(9)
    p.font.color.rgb = MIDGREY


def slide(title, subtitle=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.10))
    band.fill.solid()
    band.fill.fore_color.rgb = NAVY
    band.line.fill.background()

    box = s.shapes.add_textbox(Inches(0.6), Inches(0.30), Inches(12.1), Inches(0.85))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(30)
    p.font.bold = True
    p.font.color.rgb = NAVY

    line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.17), Inches(1.1), Inches(0.05))
    line.fill.solid()
    line.fill.fore_color.rgb = TEAL
    line.line.fill.background()

    if subtitle:
        box = s.shapes.add_textbox(Inches(0.6), Inches(1.28), Inches(12.1), Inches(0.4))
        p = box.text_frame.paragraphs[0]
        p.text = subtitle
        p.font.size = Pt(15)
        p.font.color.rgb = MIDGREY

    footer(s, len(prs.slides))
    return s


def bullets(s, items, left, top, width, height, size=17, color=GREY):
    box = s.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    for i, item in enumerate(items):
        text, level = (item if isinstance(item, tuple) else (item, 0))
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = ("• " if level == 0 else "– ") + text
        p.level = level
        p.font.size = Pt(size if level == 0 else size - 2)
        p.font.color.rgb = color
        p.space_after = Pt(7)
    return box


def caption(s, text, top=6.25):
    box = s.shapes.add_textbox(Inches(0.6), Inches(top), Inches(12.1), Inches(0.5))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(11)
    p.font.italic = True
    p.font.color.rgb = MIDGREY
    return box


def picture(s, path, left, top, max_w, max_h):
    w, h = Image.open(path).size
    scale = min(max_w / w, max_h / h)
    width = int(w * scale)
    height = int(h * scale)
    left = int(left + (max_w - width) / 2)
    top = int(top + (max_h - height) / 2)
    s.shapes.add_picture(path, left, top, width=width, height=height)


def table(s, rows, left, top, width, height, font=13, first_col=2.9):
    shape = s.shapes.add_table(len(rows), len(rows[0]), left, top, width, height)
    tbl = shape.table
    tbl.columns[0].width = Inches(first_col)
    rest = (width - Inches(first_col)) / (len(rows[0]) - 1)
    for c in range(1, len(rows[0])):
        tbl.columns[c].width = int(rest)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.text = str(val)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r == 0 else (LIGHT if r % 2 == 0 else WHITE)
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(font)
            p.font.bold = (r == 0)
            p.font.color.rgb = WHITE if r == 0 else GREY
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER


# ---------------------------------------------------------------------------
# 1. Title
# ---------------------------------------------------------------------------
s = prs.slides.add_slide(prs.slide_layouts[6])
s.background.fill.solid()
s.background.fill.fore_color.rgb = NAVY
box = s.shapes.add_textbox(Inches(0.8), Inches(2.0), Inches(11.7), Inches(1.4))
tf = box.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
p.text = "Can a Decision Tree Warn of Stock-Market Crashes?"
p.font.size = Pt(40)
p.font.bold = True
p.font.color.rgb = WHITE
box = s.shapes.add_textbox(Inches(0.8), Inches(3.45), Inches(11.7), Inches(0.8))
p = box.text_frame.paragraphs[0]
p.text = "VIX, EVT and PCA — a split test and a rolling walk-forward"
p.font.size = Pt(22)
p.font.color.rgb = RGBColor(0xB7, 0xE4, 0xDF)
line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(4.35), Inches(1.6), Inches(0.06))
line.fill.solid()
line.fill.fore_color.rgb = ORANGE
line.line.fill.background()
box = s.shapes.add_textbox(Inches(0.8), Inches(4.6), Inches(11.7), Inches(0.5))
p = box.text_frame.paragraphs[0]
p.text = "Final results  ·  1998–2025"
p.font.size = Pt(14)
p.font.color.rgb = RGBColor(0xC9, 0xD3, 0xE0)
notes(s, "About 10 minutes. The question: can a small decision tree warn of a market crash better than simply watching VIX? "
         "I will show a split test and a rolling walk-forward, then the final VIX+PCA+EVT model.")

# ---------------------------------------------------------------------------
# 2. The question
# ---------------------------------------------------------------------------
s = slide("The question", "A crash alarm, not a crystal ball")
bullets(s, [
    "A bad day: the S&P 500 falls beyond its 99% EVT danger line.",
    "The warning: at least one bad day in the next 20 trading days (~4 weeks).",
    "We do not predict the exact day or the size of the fall.",
    "Two questions: does the tree work, and does it beat the simple VIX rule?",
], Inches(0.7), Inches(1.8), Inches(11.8), Inches(3.6), size=19)
box = s.shapes.add_textbox(Inches(0.7), Inches(5.35), Inches(11.8), Inches(1.0))
tf = box.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
p.text = "Final product:  VIX + PCA + EVT"
p.font.size = Pt(24)
p.font.bold = True
p.font.color.rgb = TEAL
notes(s, "A crash alarm is a heads-up, not a prediction. The horizon is 20 trading days, about four weeks. "
         "The benchmark is a one-number rule: warn when VIX is high.")

# ---------------------------------------------------------------------------
# 3. What counts as a crash
# ---------------------------------------------------------------------------
s = slide("What counts as a crash?", "An extreme day is a loss beyond the 99% EVT danger line")
picture(s, "figures/market_context.png", Inches(0.5), Inches(1.55), Inches(12.3), Inches(4.7))
caption(s, "Red lines = extreme days. In the recent panel, grey shading = VIX+PCA+EVT alarms. "
           "There are 35 separate bad stretches in 1998–2025 and 7 in the split test.")
notes(s, "The danger line is estimated from the history of losses so that only about one day in a hundred is worse. "
         "The label is any extreme day in the next 20 trading days. The red lines are the events we are trying to warn about.")

# ---------------------------------------------------------------------------
# 4. The three clues
# ---------------------------------------------------------------------------
s = slide("The three clues", "Each captures a different kind of risk")
cols = [
    ("VIX", "The market's fear gauge",
     ["From option prices", "Forward-looking", "Rises when traders are nervous"]),
    ("EVT", "A danger line for rare losses",
     ["Estimated from the tail", "How close is the worst recent loss?", "How many recent extreme days?"]),
    ("PCA", "How the 50 stocks move together",
     ["Compresses 50 stocks into a few factors", "Rolling: 250-day window, refit every 20 days", "No future data"]),
]
for i, (head, sub, items) in enumerate(cols):
    left = Inches(0.55 + i * 4.12)
    card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, Inches(1.7), Inches(3.85), Inches(4.9))
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT
    card.line.color.rgb = RGBColor(0xD9, 0xE1, 0xEA)
    box = s.shapes.add_textbox(left + Inches(0.2), Inches(1.9), Inches(3.45), Inches(1.0))
    p = box.text_frame.paragraphs[0]
    p.text = head
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = NAVY
    p = box.text_frame.add_paragraph()
    p.text = sub
    p.font.size = Pt(13)
    p.font.color.rgb = TEAL
    bullets(s, items, left + Inches(0.2), Inches(2.9), Inches(3.45), Inches(3.4), size=14)
notes(s, "VIX is a market price, not a backward-looking statistic. EVT draws the danger line from the tail. "
         "PCA summarises how the 50 stocks move together; it is refit on a rolling window so it cannot see the future.")

# ---------------------------------------------------------------------------
# 5. The model
# ---------------------------------------------------------------------------
s = slide("The model", "One small decision tree, not a black box")
picture(s, "figures/tree_VIX_PCA_EVT.png", Inches(0.4), Inches(1.75), Inches(8.2), Inches(4.4))
bullets(s, [
    "One tree: a flowchart of yes/no questions.",
    "Depth ≤ 5; at least 40 days per leaf.",
    "Pruning chosen by nested time-series CV.",
    "The split tree is a single EVT split:",
    ("has the worst recent loss come close to the danger line?", 1),
], Inches(8.85), Inches(1.75), Inches(4.0), Inches(4.3), size=15)
caption(s, "Illustrative VIX+PCA+EVT tree trained through 2019. On this window, one EVT question is enough.")
notes(s, "The tree is deliberately small. In the split test, the pruning chose a single split on evt_ratio20: "
         "if the worst loss in the last 20 days is above 75% of the danger line, warn. "
         "That is why EVT-only and VIX+PCA+EVT produce identical alarms in the split test.")

# ---------------------------------------------------------------------------
# 6. How we test
# ---------------------------------------------------------------------------
s = slide("How we test", "Two tests, same models, same features")
cards = [
    ("Split 80/20", [
        "Train: first 80% (through 2019-05-21)",
        "Test: last 20% (2019-05-22 → 2025-10-02)",
        "7 crash episodes",
    ]),
    ("Rolling walk-forward", [
        "Train on the past; test next year",
        "1998 → 2025, annual refit",
        "35 crash episodes",
    ]),
]
for i, (head, items) in enumerate(cards):
    left = Inches(0.7 + i * 6.15)
    card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, Inches(1.75), Inches(5.8), Inches(2.5))
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT
    card.line.color.rgb = RGBColor(0xD9, 0xE1, 0xEA)
    box = s.shapes.add_textbox(left + Inches(0.25), Inches(1.95), Inches(5.3), Inches(0.5))
    p = box.text_frame.paragraphs[0]
    p.text = head
    p.font.size = Pt(20)
    p.font.bold = True
    p.font.color.rgb = NAVY
    bullets(s, items, left + Inches(0.25), Inches(2.55), Inches(5.3), Inches(1.6), size=14)
bullets(s, [
    "20-day purge at the train/test boundary: the label looks 20 days ahead.",
    "Metrics: hit rate, false-alarm rate, skill = hit − false alarm, episodes warned.",
    "An episode = one separate bad stretch; warned = alarm in the 20 days before it starts.",
], Inches(0.7), Inches(4.65), Inches(11.9), Inches(2.0), size=15)
notes(s, "The split test is like studying old exams and taking the last 20% as the exam. "
         "The rolling test refits every year and tests the next year, so every year is out-of-sample. "
         "The split test flatters a model; the rolling test is the honest check.")

# ---------------------------------------------------------------------------
# 7. Split results
# ---------------------------------------------------------------------------
s = slide("Split test 20/80 — the decent result", "Test: 2019-05-22 to 2025-10-02, 7 episodes")
table(s, [
    ["Model group", "Hit", "False alarm", "Skill", "Episodes"],
    ["EVT-heavy trees", "47.5%", "17.9%", "29.6%", "4/7"],
    ["PCA-only trees", "40.2%", "17.5%", "22.7%", "4/7"],
    ["VIX rule", "72.1%", "66.2%", "5.8%", "7/7"],
], Inches(0.8), Inches(1.8), Inches(11.7), Inches(2.4), font=15, first_col=3.2)
bullets(s, [
    "The EVT-heavy trees look strong: skill 0.30 vs 0.06 for VIX.",
    "VIX warns all 7 episodes, but rings on 66% of calm days.",
    "The tree is selective: fewer false alarms, 4 of 7 episodes warned.",
    "Caveat: only 7 episodes — this test is easy to over-read.",
], Inches(0.8), Inches(4.55), Inches(11.7), Inches(2.2), size=16)
notes(s, "This is the result that looks good: skill 0.30 for the EVT-heavy trees versus 0.06 for VIX. "
         "But VIX catches all seven episodes; it just rings on two of three calm days. "
         "The tree catches four of seven, with far fewer false alarms. Only seven episodes, so treat it as indicative.")

# ---------------------------------------------------------------------------
# 8. Rolling results
# ---------------------------------------------------------------------------
s = slide("Rolling test 1998–2025 — the honest check", "35 episodes, annual refit")
table(s, [
    ["Model", "Hit", "False alarm", "Skill", "Episodes"],
    ["VIX rule", "62.9%", "33.7%", "29.2%", "27/35"],
    ["VIX + PCA + EVT", "73.4%", "46.1%", "27.2%", "28/35"],
    ["PCA + EVT", "70.7%", "45.4%", "25.3%", "27/35"],
    ["VIX + EVT", "72.6%", "52.0%", "20.6%", "27/35"],
], Inches(0.8), Inches(1.75), Inches(11.7), Inches(3.0), font=15, first_col=3.4)
bullets(s, [
    "VIX is still the most consistent: skill 0.29, 27/35 episodes.",
    "VIX + PCA + EVT is the best tree: 28/35 episodes, but more false alarms.",
    "The tree catches more pre-crash days; VIX makes fewer false alarms.",
], Inches(0.8), Inches(5.0), Inches(11.7), Inches(1.7), size=16)
notes(s, "Over 28 years the story changes. VIX is the most consistent. The best tree is VIX+PCA+EVT: "
         "it catches 28 of 35 episodes and 73% of pre-crash days, at the cost of more false alarms. "
         "So the split test's advantage is period-specific.")

# ---------------------------------------------------------------------------
# 9. The trade-off
# ---------------------------------------------------------------------------
s = slide("The trade-off", "Hit rate vs false-alarm rate")
picture(s, "figures/hit_vs_false_alarm.png", Inches(0.4), Inches(1.55), Inches(12.5), Inches(4.6))
caption(s, "Up and to the left is better. VIX sits top-right: high hit, high false alarms. "
           "The trees sit lower-left: more selective, lower hit.")
notes(s, "This is the whole trade-off in one picture. The VIX rule is top-right: it catches a lot but rings a lot. "
         "The trees are lower-left: they ring less often and are more precise when they ring. "
         "There is no free lunch; the choice depends on the cost of a miss versus a false alarm.")

# ---------------------------------------------------------------------------
# 10. Stability
# ---------------------------------------------------------------------------
s = slide("Is it stable?", "Skill by era — the ranking changes over time")
picture(s, "figures/era_skill_heatmap.png", Inches(0.4), Inches(1.55), Inches(12.5), Inches(4.6))
caption(s, "VIX is positive in every era. The PCA-based trees are strongest in 2019–2025. "
           "EVT-only is unstable (very weak in 2005–2011).")
notes(s, "The era table is the antidote to a single-window story. VIX is positive in every era. "
         "The PCA trees improve over time and lead in 2019–2025. EVT-only is unstable. "
         "No model dominates every period.")

# ---------------------------------------------------------------------------
# 11. The tree over time
# ---------------------------------------------------------------------------
s = slide("The tree over time", "How VIX + PCA + EVT changes as history grows")
picture(s, "figures/rolling_trees/rolling_trees_VIX_PCA_EVT.png", Inches(0.4), Inches(1.72), Inches(12.5), Inches(4.3))
caption(s, "2000: one EVT split. 2008: EVT + PCA's SPE. 2020: one EVT split. 2025: 14 leaves, EVT + PCA volatility.")
notes(s, "The tree is not static. In 2000 a single EVT question is enough. In 2008, PCA's SPE enters. "
         "In 2020 it is a stump again. By 2025 it has 14 leaves and uses PCA's market-factor volatility. "
         "EVT remains the first question every year.")

# ---------------------------------------------------------------------------
# 12. Final product
# ---------------------------------------------------------------------------
s = slide("The final product: VIX + PCA + EVT", "Best full-period tree, competitive on both tests")
picture(s, "figures/skill_comparison.png", Inches(0.4), Inches(1.55), Inches(12.5), Inches(3.5))
bullets(s, [
    "Best full-period tree: skill 0.272, 28/35 episodes.",
    "Ties the best split-test skill: 0.296, 4/7 episodes.",
    "Higher hit and precision than VIX, but more false alarms.",
    "The tree is selective; VIX is the consistent benchmark.",
], Inches(0.8), Inches(5.05), Inches(11.8), Inches(1.7), size=15)
notes(s, "Why present VIX+PCA+EVT? It is the best full-period tree, it ties the best split-test skill, "
         "and it warns 28 of 35 rolling episodes. It does not dominate VIX: it has a higher hit rate but more false alarms. "
         "The honest claim is 'selective and competitive', not 'beats VIX everywhere'.")

# ---------------------------------------------------------------------------
# 13. Limitations and takeaway
# ---------------------------------------------------------------------------
s = slide("Limitations and takeaway", "What not to over-claim")
bullets(s, [
    "7 episodes in the split, 35 in the rolling test — wide uncertainty.",
    "The alarm threshold is a choice; a fixed top-20% budget is a natural alternative.",
    "Survivorship: the 50 stocks are current S&P 500 members.",
    "No bonds, commodities or other markets.",
    "All historical results are readouts, not a live forward test.",
], Inches(0.7), Inches(1.75), Inches(11.8), Inches(3.6), size=17)
box = s.shapes.add_textbox(Inches(0.7), Inches(5.3), Inches(11.8), Inches(1.2))
tf = box.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
p.text = "Takeaway:  VIX remains the consistent benchmark; VIX + PCA + EVT is the strongest tree."
p.font.size = Pt(22)
p.font.bold = True
p.font.color.rgb = TEAL
notes(s, "Be explicit about what this is not: a guarantee, a live-tested product, or a model that beats VIX everywhere. "
         "The honest takeaway is that VIX is hard to beat, and the best tree is VIX+PCA+EVT: selective, competitive, "
         "and stronger in the recent period.")

# ---------------------------------------------------------------------------
# Backup slides
# ---------------------------------------------------------------------------
s = slide("Backup — full rolling table", "All models, 1998–2025, 35 episodes")
table(s, [
    ["Model", "Hit", "False alarm", "Skill", "Episodes"],
    ["VIX rule", "62.9%", "33.7%", "29.2%", "27/35"],
    ["VIX + PCA + EVT", "73.4%", "46.1%", "27.2%", "28/35"],
    ["PCA + EVT", "70.7%", "45.4%", "25.3%", "27/35"],
    ["VIX + PCA", "62.3%", "40.9%", "21.4%", "26/35"],
    ["VIX + EVT", "72.6%", "52.0%", "20.6%", "27/35"],
    ["PCA only", "55.5%", "37.4%", "18.1%", "24/35"],
    ["EVT only", "67.1%", "56.3%", "10.8%", "27/35"],
], Inches(0.7), Inches(1.7), Inches(11.9), Inches(4.6), font=13, first_col=3.3)
notes(s, "Full rolling table for questions.")

s = slide("Backup — full split table", "All models, test 2019-05-22 to 2025-10-02, 7 episodes")
table(s, [
    ["Model", "Hit", "False alarm", "Skill", "Episodes"],
    ["EVT only", "47.5%", "17.9%", "29.6%", "4/7"],
    ["VIX + EVT", "47.5%", "17.9%", "29.6%", "4/7"],
    ["PCA + EVT", "47.5%", "17.9%", "29.6%", "4/7"],
    ["VIX + PCA + EVT", "47.5%", "17.9%", "29.6%", "4/7"],
    ["PCA only", "40.2%", "17.5%", "22.7%", "4/7"],
    ["VIX + PCA", "40.2%", "17.5%", "22.7%", "4/7"],
    ["VIX rule", "72.1%", "66.2%", "5.8%", "7/7"],
], Inches(0.7), Inches(1.7), Inches(11.9), Inches(4.8), font=13, first_col=3.3)
notes(s, "The identical rows are not a typo: the split tree is a single EVT split, so adding VIX or PCA does not change the alarm.")

s = slide("Backup — episode warnings", "Alarm in the 20 days before an episode starts")
picture(s, "figures/episodes_warned.png", Inches(0.4), Inches(1.55), Inches(12.5), Inches(4.8))
notes(s, "Episodes are separate bad stretches. The split test has 7, the rolling test 35. "
         "The VIX rule warns more episodes largely because it alarms very often.")

s = slide("Backup — feature definitions", "What the tree sees")
bullets(s, [
    "VIX: implied 30-day volatility from S&P 500 options.",
    "EVT ratio20: 20-day maximum loss divided by the current 99% VaR.",
    "EVT VaR: the current 99% danger line.",
    "EVT exceed20: number of extreme days in the last 20.",
    "PCA: PC1 volatility (5/20d), PC1 20-day sum, T2 (5d mean), SPE (5d mean).",
    "Rolling PCA: 250-day window, refit every 20 days.",
], Inches(0.7), Inches(1.8), Inches(11.8), Inches(4.5), size=17)
notes(s, "Definitions for the feature questions.")

s = slide("Backup — reproducibility", "Everything is in the final branch")
bullets(s, [
    "trees/trees.py: features, split test, walk-forward, per-year trees.",
    "trees/make_figures.py: all presentation figures.",
    "trees/make_slides.py: this deck.",
    "Run: python trees.py  →  python make_figures.py  →  python make_slides.py",
], Inches(0.7), Inches(1.8), Inches(11.8), Inches(3.5), size=17)
notes(s, "Reproducibility details for the instructor.")

prs.save("slides/final_presentation.pptx")
print("saved slides/final_presentation.pptx with", len(prs.slides), "slides")
