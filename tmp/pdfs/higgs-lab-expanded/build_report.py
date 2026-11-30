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
    label(W - M, 819, f"{page} / 9", "Sans", 8.5, MUTED, "right")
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


def callout(y, h, title, copy, fill=MINT):
    box(M, y, CW, h, fill)
    label(M + 15, y + 24, title, "SansBold", 12.4, TEAL_DARK)
    bottom = body(M + 15, y + 31, copy, CW - 30, size=10.8, leading=15.7)
    if bottom > y + h - 8:
        raise ValueError(f"Callout overflow: {title}")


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
section(458, "The project in plain language",
        "Each simulated collision is described by 30 numbers. The classifier uses those numbers to rank events "
        "by how likely they are to be Higgs signal. First, feature normalization puts those measurements on comparable scales. "
        "The project tests how quickly a CPU and a GPU can perform that step.")
section(535, "What was implemented",
        "The notebook prepares the data, checks that the custom GPU code produces the correct numbers, "
        "times four normalization paths, and trains a PyTorch multilayer perceptron (MLP) to demonstrate the classification task.")
box(M, 612, CW, 103, NAVY)
label(M + 16, 640, "Why it matters", "SansBold", 13, AQUA)
body(M + 16, 652, "The GPU-resident call took <b>0.51 ms</b>, while ordinary CUDA normalization took "
     "<b>14.60 ms</b> with allocation and round-trip transfers included. Those two measurements show how the location "
     "of the data changes the latency a program actually sees.", CW - 32, size=10.8, leading=15.8, color=white)
label(M, 751, "Google Colab · NVIDIA Tesla T4 · 250,000 events × 30 float32 features", "SansBold", 10)
label(M, 775, "Data and preprocessing  2-3    /    CUDA and benchmark  4-7    /    Classifier and conclusions  8-9", "Sans", 9.0, MUTED)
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
section(702, "Why preserve the class balance?",
        "The source data has about twice as many background events as signal events. Stratification keeps the "
        "signal proportion similar in both partitions, so the model learns and is evaluated on a comparable mixture. "
        "The fixed split seed makes that partition repeatable.")
footer(2)

page_header("02  /  PREPROCESSING DESIGN", "Why prepare the data this way?",
            "Imputation fills missing measurements. Normalization makes measurements with different scales easier to handle together. "
            "The training rows supply all the values used by both steps.")
section(162, "Fill missing entries with a per-feature mean",
        "The value -999.0 marks a missing measurement. The notebook excludes it when finding each training feature's mean, "
        "then uses that mean to fill the gaps in both partitions. This keeps the input width at 30 and lets the model and CUDA "
        "kernel work with numeric values throughout. A mean-filled entry contributes no deviation from the training mean.")
section(276, "Scale each feature using its own training statistics",
        "The notebook subtracts the training mean and divides by the training standard deviation after imputation. "
        "Centering makes zero represent a typical training value, and scaling makes one unit represent one training standard "
        "deviation. This gives inputs of different units and magnitudes a more comparable starting scale for gradient-based training.")
box(M, 396, CW, 136, NAVY)
label(M + 15, 422, "Worked example · one feature", "SansBold", 12.5, AQUA)
label(M + 15, 447, "Training readings  10, 14, 18    Mean  14    Sample std. dev.  4", "Code", 11, white)
label(M + 15, 473, "Validation reading 22     (22 − 14) / 4 = 2", "Code", 11.6, white)
label(M + 15, 500, "Validation reading -999   fill with 14, then (14 − 14) / 4 = 0", "Code", 11.6, white)
caption(542, "Illustrative values. The first result is two training standard deviations above the training mean.")
section(600, "Fit on training data to prevent leakage",
        "The held-out rows stand in for future events. If their values helped determine the mean or standard deviation, "
        "the evaluation would partly depend on information from those rows. Freezing the training statistics gives "
        "validation and future inputs the same transform.")
callout(693, 89, "What the method trades off",
        "Mean filling is simple and keeps all rows. It can hide information about which measurements were missing. "
        "The notebook also checks for features with no valid training values or zero training variance.")
footer(3)

page_header("03  /  CUDA KERNEL IMPLEMENTATION", "Map one thread to one value",
            "The notebook compiles normalize.cu and normalize_streams.cu with NVCC into shared libraries, "
            "then calls them from Python through ctypes.")
label(M, 167, "One CUDA thread per feature value", "SansBold", 14)
body(M, 176,
     "Once each feature's mean and standard deviation are known, every output value can be calculated independently. "
     "The kernel assigns one thread to each value. A thread reads that value and its feature statistics, applies the formula, "
     "and writes back to the same location.")
box(M, 243, CW, 65, NAVY)
label(M + 15, 269, "index = row * feature_count + feature", "Code", 12, AQUA)
label(M + 15, 291, "data[index] = (data[index] - mean[feature]) / std[feature]", "Code", 11.4, white)
label(M, 341, "Worked example · find row 2, feature 5", "SansBold", 14)
body(M, 350,
     "With 30 features per row and indices starting at 0, the first element of row 2 is at 60. "
     "Feature 5 is at <b>2 × 30 + 5 = 65</b>. Adjacent feature values occupy adjacent positions in memory.")
cell_w = 70
for i in range(5):
    x = M + 102 + i * 77
    label(x + cell_w / 2, 418, f"Feature {i + 3}", "SansBold", 9.4, MUTED, "center")
for row_idx in range(1, 4):
    y = 428 + (row_idx - 1) * 31
    label(M, y + 18, f"Row {row_idx}", "SansBold", 10.2)
    for i in range(5):
        feature = i + 3
        x = M + 102 + i * 77
        chosen = row_idx == 2 and feature == 5
        box(x, y, cell_w, 26, TEAL if chosen else MINT if row_idx == 2 else PALE, 4)
        label(x + cell_w / 2, y + 18, str(row_idx * 30 + feature),
              "Code", 11, white if chosen else INK, "center")
caption(531, "<b>Figure 2.</b> Each number is a position in the flattened array. Only a few rows and features are shown.")
section(570, "Why put the feature dimension on the x axis?",
        "CUDA schedules threads in groups called warps. Nearby threads in the same warp read nearby addresses, "
        "which lets the GPU combine those requests into fewer memory transactions. This is called coalescing [3]. "
        "The contiguous row-major layout also makes the kernel's index formula agree with PyTorch's storage.")
section(676, "Why use a two-dimensional block?",
        "The grid mirrors the table. The x axis covers features and the y axis covers rows. The notebook uses 32 × 32 blocks, "
        "so each block covers up to 32 rows. Width 30 leaves two unused feature lanes per warp. Bounds checks skip those "
        "lanes and rows past the end of the final block.")
footer(4)

page_header("04  /  STREAMS AND PINNED MEMORY", "Reduce the cost of data movement",
            "For a host-to-host operation, the GPU input must be copied from system memory and the output must be copied back. "
            "The project uses pinned memory and CUDA streams to improve this path.")
section(163, "Pinned memory keeps the transfer buffer ready",
        "Pinned memory stays in physical RAM while the GPU transfers data. It supports asynchronous copies and can improve transfer "
        "bandwidth [3]. The notebook creates one pinned PyTorch buffer and resets it in place between trials. "
        "The NumPy view shares that same memory and holds its address for the CUDA calls.")
section(272, "Two streams let independent chunks run concurrently",
        "A stream is an ordered queue of GPU work. Each chunk is copied to its own GPU buffer, normalized, and copied back. "
        "The second chunk can begin independently of the first. On supported hardware, a copy for one chunk can "
        "overlap with kernel work from the other [3]. The code waits for both streams before returning the result.")
label(M, 378, "Possible operation overlap", "SansBold", 13)
for row, start in enumerate((M + 82, M + 160)):
    y = 396 + row * 43
    label(M, y + 19, f"Stream {row}", "SansBold", 9.7)
    cursor = start
    for width, title, color in ((97, "Host to GPU", SKY), (75, "Kernel", MINT), (97, "GPU to host", SKY)):
        box(cursor, y, width, 29, color, 5)
        label(cursor + width / 2, y + 19, title, "SansBold", 9.3, INK, "center")
        cursor += width + 12
arrow(M + 81, 488, W - M - 18, 488)
label(W - M - 18, 505, "Time", "Sans", 9.2, MUTED, "right")
caption(516, "<b>Figure 3.</b> Example schedule. Bar widths and positions illustrate possible overlap and do not represent measured stage timings.")
section(577, "Split by rows so every value stays in the result",
        "The first chunk receives the extra row when the total is odd. In the 10,001-row check, the chunks contain "
        "5,001 and 5,000 rows. Separate chunk sizes and starting offsets ensure each copy and kernel call covers its own rows.")
callout(686, 94, "When this approach helps",
        "Pinned buffers and streams are useful when data must move between host and GPU. Pinning uses page-locked host RAM "
        "and stream setup adds overhead. Reuse helps amortize buffer setup, and profiling can show whether copies and kernels overlap.")
footer(5)

page_header("05  /  VERIFICATION AND EXPERIMENT DESIGN", "Check the output before timing",
            "The benchmark compares implementations of the same z-score transform. A CPU reference check tests the GPU results "
            "before the notebook reports latency.")
label(M, 163, "Correctness on 10,001 rows × 30 features", "SansBold", 14)
box(M, 178, CW, 28, NAVY, 5)
for x, t in ((M + 12, "Compared with CPU reference"), (M + 249, "Max. absolute error"), (M + 403, "Check")):
    label(x, 197, t, "SansBold", 9.8, white)
for i, name in enumerate(("Single-stream CUDA", "Two-stream CUDA with pinned memory")):
    y = 210 + i * 31
    box(M, y, CW, 28, PALE, 4)
    label(M + 12, y + 18, name, "Sans", 10.5)
    label(M + 249, y + 18, "0.000e+00", "Code", 10.7)
    label(M + 403, y + 18, "Passed", "SansBold", 10.4, TEAL)
body(M, 281,
     "The notebook checked contiguous input and a pinned stream buffer. It compared element by element with absolute and "
     "relative tolerances of 1e-5. The maximum absolute error is the largest observed difference between any pair of "
     "corresponding values. Both checked paths reported zero on this input [1].")
label(M, 377, "What starts and stops each timer?", "SansBold", 14)
for index, (title, meaning) in enumerate((
    ("PyTorch CPU", "Wall-clock time for the CPU tensor expression. Input and output are in host memory."),
    ("CUDA with transfers", "Wall-clock time for device allocation, copying in, normalization, copying out, and cleanup."),
    ("Two streams with pinned memory", "Wall-clock time including device and stream setup, both chunks, synchronization, and cleanup."),
    ("CUDA compute only", "CUDA events around a synchronized GPU call. The feature matrix and statistics are already on the device."),
)):
    y = 390 + index * 58
    box(M, y, CW, 52, PALE, 5)
    label(M + 12, y + 18, title, "SansBold", 10.6)
    body(M + 12, y + 23, meaning, CW - 24, size=9.7, leading=13.1)
section(650, "Why use a warm-up and a median?",
        "A warm-up runs before measurement to reduce first-use effects. Each path is then measured ten times. "
        "The median represents a typical trial and is less sensitive to unusually slow runs. Input resets for the in-place "
        "CUDA paths happen outside the measured interval, so each trial starts from the same imputed, unnormalized values.")
footer(6)

page_header("06  /  PERFORMANCE RESULTS", "Normalization latency on a T4",
            "One warm-up per path, then 10 measured iterations. All cases use the same 250,000 × 30 float32 "
            "matrix and fixed training statistics. Reported times are medians from the attached run [1].")

values = (
    ("PyTorch CPU", 38.52, "Baseline", "16.18-43.78", HexColor("#53667A")),
    ("CUDA with transfers", 14.60, "2.64×", "14.42-15.87", BLUE),
    ("Two CUDA streams + pinned memory", 6.13, "6.28×", "6.09-6.22", TEAL),
    ("CUDA compute only", 0.51, "75.82×", "0.50-0.56", HexColor("#546CB6")),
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
caption(357, "<b>Figure 4.</b> Median latency in milliseconds. Each bar reflects the timing scope described on page 6.")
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
section(575, "How to read the speedup",
        "Divide the CPU median by the GPU median. For the pinned two-stream path, <b>38.52 ÷ 6.13 ≈ 6.28</b>. "
        "The single-stream host-to-host path took <b>2.38× as long</b> (14.60 ms), a <b>58.0% latency reduction</b> with two streams and pinning. This comparison changes "
        "both stream count and host memory type. The CPU trials varied from 16.18 to 43.78 ms, so these ratios describe this Colab run.")
section(685, "Why the device-only number is so much smaller",
        "The feature matrix holds 7.5 million float32 values, or 30 MB. A round trip moves the feature matrix in both "
        "directions. The 0.51 ms measurement starts with data on the GPU and leaves the result there. "
        "It describes the cost of a device-resident normalization call.")
footer(7)

page_header("07  /  CLASSIFICATION MODEL", "How the classifier learns",
            "The PyTorch model uses CPU-normalized features. It learns from 200,000 training events on the GPU "
            "and produces a signal score for each of the 50,000 validation events.")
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
caption(389, "<b>Figure 5.</b> Mean training loss fell from 0.4520 to 0.3543 over 10 epochs [1].")
section(445, "Why use a multilayer perceptron?",
        "One input corresponds to each of the 30 features. The two fully connected hidden layers can learn interactions "
        "between features, and their ReLU activations let the model learn nonlinear patterns. The final sigmoid gives a score "
        "between 0 and 1. Binary cross-entropy penalizes confident wrong predictions, and Adam updates the weights after each batch.")
section(557, "Why report ROC AUC?",
        "Any fixed decision threshold trades off catching more signal events against flagging more background. "
        "The receiver operating characteristic (ROC) curve tracks that trade-off across thresholds. Its area (AUC) summarizes "
        "signal-versus-background ranking without picking a threshold [4]. AUC of 0.5 corresponds to chance ranking.")
callout(678, 98, "What the two model results tell us",
        "Lower training loss shows the model improved on the data it learned from. The held-out AUC of <b>0.9074</b> "
        "shows strong ranking on this validation split. The speed benchmarks measure preprocessing, and this AUC evaluates the model.")
footer(8)

page_header("08  /  CONCLUSIONS AND REPRODUCIBILITY", "What the experiment establishes",
            "The project demonstrates correct GPU normalization on the checked input and lower host-to-host latency "
            "on the reported T4 run.")
section(158, "Choose the execution path based on where the data lives",
        "When the input and output must stay on the CPU side, the pinned two-stream path was the fastest measured option. "
        "When another operation already runs on the GPU, the device-resident result illustrates the benefit of removing extra copies. "
        "Keeping normalized features on the GPU is a natural design for future GPU inference integration.")
section(272, "What the measurements leave open",
        "The run covered one GPU session and one matrix size. It did not include native PyTorch GPU normalization or isolate "
        "the benefit of streams from the benefit of pinned allocation. The classifier received CPU-normalized inputs, so the experiment "
        "did not measure an input-to-prediction speedup.")
section(383, "How to extend the experiment",
        "Compare one and two streams using the same pinned buffers across several batch sizes. Add native PyTorch GPU "
        "normalization and use a profiler to check overlapping work. Connect the custom kernel to the same trained classifier, "
        "verify prediction agreement, and measure total time from input to prediction.")
label(M, 497, "Reproduce the run", "SansBold", 14)
for index, step in enumerate((
    "Open the notebook in Colab and choose a Tesla T4 runtime.",
    "For the first download, accept the Kaggle rules and enable the notebook's access to the KAGGLE_API_TOKEN secret.",
    "Run Section 1 once, then run the six setup cells, the four normalization benchmarks, and the classifier.",
), start=1):
    y = 513 + (index - 1) * 34
    label(M, y + 11, f"{index}.", "SansBold", 10.2, TEAL)
    body(M + 20, y, step, CW - 20, size=10.2, leading=13.7)
rule(M, 635, W - M, 635)
label(M, 657, "Sources", "SansBold", 12)
references = (
    "Executed <font name='Code'>higgs_pipeline.ipynb</font>, supplied Colab outputs from Setup Cells 1-6 and Sections 2-7.",
    'Adam-Bourdarios et al., <i>The Higgs boson machine learning challenge</i>, PMLR 42 (2015). '
    '<link href="https://proceedings.mlr.press/v42/cowa14.html" color="#265D9D">PMLR paper</link>.',
    'NVIDIA, <i>CUDA C++ Best Practices Guide</i>, GPU timing and memory optimization. '
    '<link href="https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html" color="#265D9D">NVIDIA documentation</link>.',
    'scikit-learn, <i>roc_auc_score</i>. '
    '<link href="https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html" color="#265D9D">Metric documentation</link>.',
)
for i, entry in enumerate(references, start=1):
    y = 669 + (i - 1) * 24
    label(M, y + 10, f"[{i}]", "SansBold", 9, TEAL)
    body(M + 19, y, entry, CW - 19, size=9.1, leading=12)
footer(9)
c.save()
print(OUT)

