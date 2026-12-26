"""
make_screens.py
Lays out excerpts of the saved console logs in the outputs folder as readable
figures for the report. The images are labelled as saved output logs: they are
not screenshots. The real screenshots of predict_url.py running in PyCharm are
figures/pycharm_predict_1.png and figures/pycharm_predict_2.png.
Run from inside the project folder:  python make_screens.py
"""
import os
from PIL import Image, ImageDraw, ImageFont
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = 2                                   # draw at double size so the text stays sharp
MONO = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",   # Linux
        "C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/cour.ttf",  # Windows
        "/System/Library/Fonts/Menlo.ttc", "/Library/Fonts/Courier New.ttf"]  # macOS


def load_font(size):
    for path in MONO:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


font = load_font(15 * S)
small = load_font(13 * S)
MAROON, PINK, PAPER, RULE, INK, GREY = "#6e1f2f", "#f4ecee", "#fbfafa", "#d8cfd1", "#2b2b2b", "#6b6466"


def log_figure(lines, log_file, command, out):
    """Draw part of a saved log as a light panel with a header naming the log file."""
    header = f"SAVED OUTPUT LOG  |  {log_file}"
    sub = f"produced by:  {command}"
    char_w = font.getlength("M")
    width = int(max(max((len(l) for l in lines), default=0) * char_w,
                    small.getlength(header), small.getlength(sub)) + 60 * S)
    line_h = 20 * S
    top = 58 * S
    height = top + len(lines) * line_h + 18 * S
    im = Image.new("RGB", (width, height), PAPER)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, width, top - 10 * S], fill=PINK)
    d.rectangle([0, 0, 5 * S, height], fill=MAROON)
    d.text((20 * S, 8 * S), header, fill=MAROON, font=small)
    d.text((20 * S, 26 * S), sub, fill=GREY, font=small)
    d.rectangle([0, 0, width - 1, height - 1], outline=RULE, width=S)
    for i, line in enumerate(lines):
        colour = MAROON if line.startswith("=") or line.startswith("STAGE") else INK
        d.text((20 * S, top + i * line_h), line, fill=colour, font=font)
    im.save(out)


def block(path, start, end=None):
    txt = open(path).read().splitlines()
    s = next(i for i, l in enumerate(txt) if start in l) - 1
    e = len(txt) if end is None else next(i for i, l in enumerate(txt) if end in l and i > s + 1) - 1
    return txt[max(s, 0):e]


A2 = "outputs/activity2_console.txt"
cmd = "python activity2_phishing.py"
log_figure(block(A2, "STAGE 1", "STAGE 4"), A2, cmd, "figures/shot_stage1_3.png")
log_figure(block(A2, "STAGE 4", "Random Forest classification report"), A2, cmd, "figures/shot_stage4_6.png")
log_figure(block(A2, "Random Forest classification report", "STAGE 8"), A2, cmd, "figures/shot_stage7.png")
log_figure(block(A2, "STAGE 8", "STAGE 9"), A2, cmd, "figures/shot_stage8.png")
log_figure(block(A2, "STAGE 9"), A2, cmd, "figures/shot_stage9_10.png")
log_figure(open("outputs/predict_console.txt").read().splitlines(), "outputs/predict_console.txt",
           "python predict_url.py", "figures/shot_predict_v2.png")
log_figure(open("outputs/iter1_predict_console.txt").read().splitlines(), "outputs/iter1_predict_console.txt",
           "ITER=1 python predict_url.py", "figures/shot_predict_v1.png")
A1 = open("outputs/activity1_console.txt").read().splitlines()
k = next(i for i, l in enumerate(A1) if l.startswith("Linear Regression"))
log_figure(A1[:k], "outputs/activity1_console.txt", "python activity1_algorithms.py", "figures/shot_activity1.png")
log_figure(A1[k:], "outputs/activity1_console.txt", "python activity1_algorithms.py", "figures/shot_linreg.png")
log_figure(open("outputs/predict_typed_console.txt").read().splitlines(), "outputs/predict_typed_console.txt",
           'python predict_url.py "http://hbl-secure-verify.online/login" "https://www.uettaxila.edu.pk"',
           "figures/shot_predict_typed.png")
log_figure(open("outputs/improvement_console.txt").read().splitlines(), "outputs/improvement_console.txt",
           "python improvement_ngrams.py", "figures/shot_ngram.png")

# Activity 1 chart
r = pd.read_csv("outputs/activity1_results.csv").set_index("Algorithm")[["Accuracy", "Recall", "F1"]]
ax = r.plot.bar(figsize=(7.5, 3.6), color=["#6e1f2f", "#b9a9ac", "#2b2b2b"], rot=0, width=.75)
ax.set_ylim(0.7, 1.0); ax.set_title("Healthcare demo: test scores per algorithm"); ax.legend(frameon=False, ncol=3)
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=.3)
plt.tight_layout(); plt.savefig("figures/activity1_chart.png", dpi=200)
