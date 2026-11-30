from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "output" / "pdf" / "Higgs_CUDA_PAgP_Lab_Report.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)

FONT_DIR = Path("C:/Windows/Fonts")
for name, file in (
    ("Sans", "segoeui.ttf"),
    ("SansBold", "segoeuib.ttf"),
    ("Serif", "georgia.ttf"),
    ("Code", "consola.ttf"),
):
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="SansBold")

W, H = A4
M = 51
CW = W - 2 * M
INK = HexColor("#142439")
MUTED = HexColor("#45566B")
TEAL = HexColor("#00746B")
TEAL_DARK = HexColor("#00564D")
MINT = HexColor("#E7F4F0")
SKY = HexColor("#E9F0FA")
BLUE = HexColor("#265D9D")
LINE = HexColor("#D4DEE9")
PALE = HexColor("#F3F6FA")
NAVY = HexColor("#102238")
LIGHT_ON_DARK = HexColor("#B7CDDE")
AQUA = HexColor("#9FE3CF")
PAPER = HexColor("#FCFDFE")

c = Canvas(str(OUT), pagesize=A4, pageCompression=1)
c.setTitle("CUDA-Accelerated Normalization for Higgs Boson Classification")
c.setSubject("PAgP laboratory project report based on the completed Google Colab T4 run")


def label(x, y, value, font="Sans", size=11, color=INK, align="left"):
    c.setFillColor(color)
    c.setFont(font, size)
    draw = {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}[align]
    draw(x, H - y, value)


def body(x, y, value, width=CW, size=11, leading=16.2, color=MUTED):
    p = Paragraph(value, ParagraphStyle(
        "report", fontName="Sans", fontSize=size, leading=leading, textColor=color,
        alignment=TA_LEFT, splitLongWords=False,
    ))
    _, h = p.wrap(width, H)
    p.drawOn(c, x, H - y - h)
    return y + h


def box(x, y, w, h, fill, radius=8):
    c.setFillColor(fill)
    if radius:
        c.roundRect(x, H - y - h, w, h, radius, fill=1, stroke=0)
    else:
        c.rect(x, H - y - h, w, h, fill=1, stroke=0)


def rule(x1, y1, x2, y2, color=LINE, width=0.8):
    c.setStrokeColor(color)
    c.setLineWidth(width)
    c.line(x1, H - y1, x2, H - y2)


def arrow(x1, y1, x2, y2):
    rule(x1, y1, x2, y2, TEAL, 1.05)
    if x1 == x2:
        rule(x2 - 3.5, y2 - 4.5, x2, y2, TEAL, 1.05)
        rule(x2 + 3.5, y2 - 4.5, x2, y2, TEAL, 1.05)
    else:
        rule(x2 - 4.5, y2 - 3.5, x2, y2, TEAL, 1.05)
        rule(x2 - 4.5, y2 + 3.5, x2, y2, TEAL, 1.05)


def canvas_base():
    box(0, 0, W, H, PAPER, 0)


def footer(page):
    rule(M, 800, W - M, 800)
    label(M, 819, "PAgP laboratory project  /  Higgs CUDA kernel", "SansBold", 8.5, MUTED)
    label(W - M, 819, f"{page} / 5", "Sans", 8.5, MUTED, "right")
    c.showPage()


def page_header(section, title, summary):
    canvas_base()
    label(M, 49, section, "SansBold", 10, TEAL)
    label(M, 87, title, "Serif", 28)
    bottom = body(M, 101, summary, size=11.2, leading=16.8)
    if bottom > 145:
        raise ValueError(f"Header overflow on {section}")


def caption(y, value):
    return body(M, y, value, size=9.3, leading=13.0)


def section(y, title, copy):
    label(M, y, title, "SansBold", 14)
    return body(M, y + 9, copy)


def node(x, y, w, title, description, fill=PALE, h=62):
    box(x, y, w, h, fill)
    label(x + 14, y + 21, title, "SansBold", 11)
    bottom = body(x + 14, y + 26, description, w - 28, size=9.6, leading=12.7)
    if bottom > y + h - 5:
        raise ValueError(f"Diagram node overflow: {title}")


canvas_base()
box(0, 0, W, 302, NAVY, 0)
box(M, 53, 35, 3, AQUA, 0)
label(M, 80, "PAgP LABORATORY PROJECT REPORT", "SansBold", 10.4, AQUA)
for y, title in (
    (133, "CUDA-Accelerated"),
    (179, "Feature Normalization"),
    (225, "for Higgs Classification"),
):
    label(M, y, title, "Serif", 35.0, white)
body(
    M, 244, "Custom CUDA kernels and a PyTorch classifier evaluated on simulated ATLAS events.",
    CW - 28, size=12, leading=17, color=LIGHT_ON_DARK,
)
card_gap = 10
card_w = (CW - 2 * card_gap) / 3
for index, (value, title, detail) in enumerate((
    ("6.13 ms", "Two CUDA streams", "Median with host transfers"),
    ("6.28×", "Speedup vs CPU", "For host-to-host normalization"),
    ("0.9074", "Validation ROC AUC", "On 50,000 held-out events"),
)):
    x = M + index * (card_w + card_gap)
    box(x, 320, card_w, 100, MINT if index < 2 else SKY)
    label(x + 12, 355, value, "Serif", 23.5, TEAL_DARK if index < 2 else BLUE)
    label(x + 12, 380, title, "SansBold", 10.5)
    body(x + 12, 387, detail, card_w - 24, size=9.3, leading=12.7)
section(458, "Project objective",
        "Measure how much a custom CUDA implementation reduces z-score normalization time on tabular data. "
        "The experiment compares CPU execution, GPU-resident execution, and two CUDA paths that return the result to host memory.")
section(535, "What was implemented",
        "A two-dimensional CUDA kernel, a pinned-memory pipeline using two CUDA streams, a CPU-reference correctness check, "
        "and a PyTorch multilayer perceptron (MLP). The MLP uses features transformed with statistics fitted on the training split.")
box(M, 612, CW, 103, NAVY)
label(M + 16, 640, "Why it matters", "SansBold", 13, AQUA)
body(M + 16, 652, "The GPU-resident call took <b>0.51 ms</b>, while ordinary CUDA normalization took "
     "<b>14.60 ms</b> with allocation and round-trip transfers included. Those two measurements show how the location "
     "of the data changes the latency a program actually sees.", CW - 32, size=10.8, leading=15.8, color=white)
label(M, 754, "MEASURED WORKLOAD", "SansBold", 9, TEAL)
label(M, 776, "Google Colab · NVIDIA Tesla T4 · 250,000 events × 30 float32 features", "Sans", 10.5)
footer(1)

page_header("01  /  DATA AND METHODOLOGY", "From raw events to evaluation",
            "The project uses the 2014 Higgs Boson Machine Learning Challenge training data. "
            "ATLAS supplied simulated events with Higgs signal and background labels [2].")
box(M, 152, CW, 58, PALE)
for ix, (value, name) in enumerate((
    ("85,667", "Signal events · 34.27%"),
    ("164,333", "Background events · 65.73%"),
    ("1,580,052", "Missing feature entries · 21.07%"),
)):
    x = M + 13 + ix * (CW / 3)
    label(x, 176, value, "SansBold", 15.5)
    label(x, 194, name, "Sans", 9.0, MUTED)
cx = W / 2
node(M, 231, CW, "Load raw training.csv", "Map signal to 1 and background to 0. Exclude EventId and Weight from the feature matrix.")
arrow(cx, 293, cx, 310)
node(M, 311, CW, "Split raw rows into training and validation",
     "Use a stratified 80/20 split with random_state = 42. Preserve the class balance across the two partitions.")
arrow(cx, 373, cx, 390)
node(M, 391, CW, "Fit preprocessing on 200,000 training rows",
     "Treat -999.0 as missing. Learn each feature's imputation mean, then fit its z-score mean and standard deviation after imputation.",
     MINT)
arrow(cx, 453, cx, 470)
node(M, 471, CW, "Prepare both partitions for normalization",
     "Impute the 50,000 validation rows with the training means. Store both partitions as contiguous row-major float32 tensors.",
     MINT)
rule(cx, 533, cx, 545, TEAL, 1.05)
gap = 18
w2 = (CW - gap) / 2
left_center, right_center = M + w2 / 2, W - M - w2 / 2
rule(left_center, 545, right_center, 545, TEAL, 1.05)
arrow(left_center, 545, left_center, 561)
arrow(right_center, 545, right_center, 561)
node(M, 562, w2, "Normalization benchmark",
     "Combine the imputed rows for timing. Apply the same z-score transform on CPU and CUDA.", SKY, 74)
node(M + w2 + gap, 562, w2, "MLP training and evaluation",
     "Train on CPU-normalized training features and score the held-out partition on the GPU.", SKY, 74)
caption(645, "<b>Figure 1.</b> Data flow in the executed notebook [1]. The benchmark combines rows after the statistics have been fitted.")
section(702, "Z-score normalization",
        "For feature f, compute z = (x − μ<sub>f</sub>) / σ<sub>f</sub>, where μ<sub>f</sub> and σ<sub>f</sub> are "
        "the mean and standard deviation from the imputed training set. Fitting them before applying them to validation prevents data leakage.")
footer(2)

page_header("02  /  CUDA IMPLEMENTATION", "How the CUDA paths work",
            "The notebook compiles normalize.cu and normalize_streams.cu with NVCC into shared libraries, "
            "then calls them from Python through ctypes.")
label(M, 167, "One CUDA thread per feature value", "SansBold", 14)
body(M, 176,
     "The kernel launches 32 × 32 thread blocks. The x dimension maps to features and the y dimension maps to rows. "
     "Threads on the x axis access adjacent elements in a row, which helps coalesce memory accesses [3]. "
     "Bounds checks handle the 30-feature width and partial row blocks.")
box(M, 243, CW, 65, NAVY)
label(M + 15, 269, "index = row * feature_count + feature", "Code", 12, AQUA)
label(M + 15, 291, "data[index] = (data[index] - mean[feature]) / std[feature]", "Code", 11.4, white)
label(M, 341, "Two-stream scheduling", "SansBold", 14)
body(M, 350,
     "The benchmark allocates one page-locked PyTorch host buffer and reuses it. A NumPy view exposes "
     "the same allocation to CUDA. Each chunk has its own row count and device buffer, so an odd-sized input retains its final row.")
x_start = M + 95
bar_w = 113
for i, title in enumerate(("Host to GPU", "Normalize", "GPU to host")):
    x = x_start + i * 134
    for y in (414, 452):
        box(x, y, bar_w, 29, (SKY, MINT, SKY)[i], radius=5)
        label(x + bar_w / 2, y + 19, title, "SansBold", 9.7, INK, "center")
        if i < 2:
            arrow(x + bar_w + 3, y + 14, x + 130, y + 14)
label(M, 433, "Stream 0", "SansBold", 10)
label(M, 471, "Stream 1", "SansBold", 10)
caption(491, "<b>Figure 2.</b> Operations are ordered within each stream. The device can overlap eligible "
        "operations across streams. The diagram shows the scheduling design [3].")
label(M, 556, "Correctness on 10,001 rows × 30 features", "SansBold", 14)
box(M, 573, CW, 28, NAVY, 5)
for x, t in ((M + 12, "Compared with CPU reference"), (M + 249, "Max. absolute error"), (M + 403, "Check")):
    label(x, 592, t, "SansBold", 9.8, white)
for i, name in enumerate(("Single-stream CUDA", "Two-stream CUDA with pinned memory")):
    y = 605 + i * 31
    box(M, y, CW, 28, PALE, 4)
    label(M + 12, y + 18, name, "Sans", 10.5)
    label(M + 249, y + 18, "0.000e+00", "Code", 10.7)
    label(M + 403, y + 18, "Passed", "SansBold", 10.4, TEAL)
body(M, 678,
     "The run confirmed contiguous input and a pinned streams buffer. It used absolute and relative tolerances of 1e-5. "
     "The 10,001 rows split into 5,001 and 5,000, exercising the odd-row case against the PyTorch reference [1].")
footer(3)

page_header("03  /  PERFORMANCE RESULTS", "Normalization latency on a T4",
            "One warm-up per path, then 10 measured iterations. All cases use the same 250,000 × 30 float32 "
            "matrix and fixed training statistics. Reported times are medians from the attached run [1].")

values = (
    ("PyTorch CPU", 38.52, "Baseline", "16.18–43.78", HexColor("#53667A")),
    ("CUDA with transfers", 14.60, "2.64×", "14.42–15.87", BLUE),
    ("Two CUDA streams + pinned memory", 6.13, "6.28×", "6.09–6.22", TEAL),
    ("CUDA compute only", 0.51, "75.82×", "0.50–0.56", HexColor("#546CB6")),
)
chart_x = M + 5
chart_w = CW - 71
for i, (name, value, _, _, color) in enumerate(values):
    y = 164 + i * 46
    label(chart_x, y, name, "SansBold", 10.4)
    box(chart_x, y + 8, chart_w, 12, PALE, 2)
    length = chart_w * value / 40
    box(chart_x, y + 8, length, 12, color, 2)
    label(chart_x + length + 8, y + 18, f"{value:.2f} ms", "SansBold", 9.8)
axis_y = 325
rule(chart_x, axis_y, chart_x + chart_w, axis_y)
for tick in range(0, 41, 10):
    x = chart_x + chart_w * tick / 40
    rule(x, axis_y, x, axis_y + 4)
    label(x, axis_y + 18, f"{tick}", "Sans", 9, MUTED, "center")
label(W - M, axis_y + 18, "ms", "SansBold", 9.3, MUTED, "right")
caption(357, "<b>Figure 3.</b> Median time in milliseconds. The device-resident path uses a narrower timing scope.")
box(M, 387, CW, 28, NAVY, 5)
columns = (M + 11, M + 252, M + 330, M + 412)
for x, name in zip(columns, ("Path", "Median", "vs CPU", "Range (ms)")):
    label(x, 406, name, "SansBold", 9.6, white)
for index, (name, value, speedup, spread, _) in enumerate(values):
    y = 418 + index * 27
    box(M, y, CW, 24, PALE if index != 2 else MINT, 4)
    for x, item in zip(columns, (name, f"{value:.2f} ms", speedup, spread)):
        label(x, y + 16, item, "Sans", 10)
caption(533, "Ranges come from the printed trials. Speedups use the notebook's unrounded medians.")
section(575, "What each timer includes",
        "The CPU runs PyTorch z-score arithmetic. The GPU-resident path uses CUDA events around a synchronized call, "
        "with input copies outside the event interval. Host-to-host timings include device allocation and transfers. "
        "The 30 MB feature matrix crosses the host-device boundary in each direction. Host-buffer allocation and input reset are outside the timer.")
section(676, "What the comparison shows",
        "The pinned two-stream path took <b>58.0% less time</b> than the ordinary CUDA round trip (<b>2.38× faster</b>). "
        "This run changes both host memory type and stream count, so the measured gain applies to their combination. "
        "The notebook did not profile actual transfer overlap.")
footer(4)

page_header("04  /  CLASSIFIER AND CONCLUSIONS", "Classification and next steps",
            "The PyTorch MLP trains and runs on the GPU using CPU-normalized features. ROC AUC measures how well "
            "the classifier ranks signal ahead of background on the held-out data.")
box(M, 151, CW, 55, SKY)
label(M + 13, 173, "30 → 128 → 64 → 1", "SansBold", 13, BLUE)
label(M + 13, 191, "ReLU hidden layers · sigmoid output · binary cross-entropy", "Sans", 10.1, MUTED)
label(W - M - 13, 174, "0.9074", "Serif", 16, BLUE, "right")
label(W - M - 13, 191, "Validation ROC AUC", "SansBold", 9.4, BLUE, "right")
body(M, 217, "Adam optimizer · learning rate 0.001 · batch size 1,024 · 10 epochs", size=10.7, leading=15)
label(M, 247, "Training loss", "SansBold", 8.7, MUTED)
loss = (0.4520, 0.3811, 0.3718, 0.3666, 0.3628, 0.3602, 0.3584, 0.3565, 0.3552, 0.3543)
x1, x2 = M + 35, W - M - 18
y1, y2 = 253, 346
def loss_y(value):
    return y2 - (value - 0.35) / (0.46 - 0.35) * (y2 - y1)

for tick in (0.35, 0.40, 0.45):
    y = loss_y(tick)
    rule(x1, y, x2, y)
    label(x1 - 7, y + 3, f"{tick:.2f}", "Sans", 8.5, MUTED, "right")
points = [(x1 + i * (x2 - x1) / 9, loss_y(value)) for i, value in enumerate(loss)]
for start, end in zip(points, points[1:]):
    rule(*start, *end, TEAL, 1.8)
for i, (x, y) in enumerate(points):
    c.setFillColor(TEAL)
    c.circle(x, H - y, 2.7, stroke=0, fill=1)
    label(x, 363, str(i + 1), "Sans", 8.8, MUTED, "center")
label(x2, 380, "Epoch", "SansBold", 8.7, MUTED, "right")
caption(389, "<b>Figure 4.</b> Mean training loss fell from 0.4520 to 0.3543 over 10 epochs [1].")
section(432, "Impact and limits",
        "On this T4 run, the optimized host-to-host path reduced preprocessing latency for a real ML workload. "
        "The size of the gap between GPU-resident and round-trip timing motivates keeping normalized features on the GPU before inference. "
        "The benchmark covers normalization only. It uses one hardware session and has no native PyTorch GPU baseline.")
section(525, "Follow-up experiment",
        "Compare one and two streams with the same pinned buffer over several batch sizes. Add native PyTorch GPU normalization "
        "and profile copies and kernels. Then feed CUDA-normalized data directly into the same MLP and time input to prediction.")
section(606, "Reproduce the experiment",
        "In Colab, select a T4 runtime. For the first download, accept the Kaggle competition rules and grant the notebook access "
        "to the <font name='Code'>KAGGLE_API_TOKEN</font> secret. Run Section 1 once, then run the six setup cells followed by the benchmark and classifier sections.")
rule(M, 682, W - M, 682)
label(M, 701, "Sources", "SansBold", 12)
references = (
    "Executed <font name='Code'>higgs_pipeline.ipynb</font>, supplied Colab outputs from Setup Cells 1–6 and Sections 2–7.",
    'Adam-Bourdarios et al., <i>The Higgs boson machine learning challenge</i>, PMLR 42 (2015). '
    '<link href="https://proceedings.mlr.press/v42/cowa14.html" color="#265D9D">PMLR paper</link>.',
    'NVIDIA, <i>CUDA C++ Best Practices Guide</i>, GPU timing and memory optimization. '
    '<link href="https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html" color="#265D9D">NVIDIA documentation</link>.',
)
for i, entry in enumerate(references, start=1):
    y = 711 + (i - 1) * 20
    label(M, y + 10, f"[{i}]", "SansBold", 9, TEAL)
    body(M + 19, y, entry, CW - 19, size=9.1, leading=12)
footer(5)
c.save()
print(OUT)

