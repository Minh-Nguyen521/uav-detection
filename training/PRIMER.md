# Primer: Small Object Detection in UAV Imagery

Background knowledge for this thesis. Written for someone who has not done
object detection before.

**What this project is, in three sentences.** A drone camera sees objects that
are only a few dozen pixels wide. The standard fix is *tiling*: cut the frame
into small pieces and run the detector on each piece. This thesis says: most of
those pieces are empty, so predict where the objects are with a tiny network
first, and only run the detector where it will find something.

**The one claim** (from `main.tex`, Section "Thesis and General Approach"):

> Part of the inference cost of tiled detection is spent where there is nothing
> to detect, and the decision of where to spend it can be made by a network
> small enough that deciding costs less than it saves.

**The method** is Density-Adaptive Tiling (DAT):

```
frame  ->  downscale  ->  density network  ->  heatmap of "how crowded"
                                                     |
                                    pick only the high-density tiles
                                                     |
                             run YOLO on those tiles  ->  merge boxes
```

**The new thing you are building** is the *density network*. The detector is
off-the-shelf YOLO. You are not inventing a detector.

**Your plan:** VisDrone only, 256 px tiles, Ultralytics YOLOv8s, trained on
Kaggle or Colab, 1-2 months. This is a school project. Beating published
state-of-the-art is *not* required. A clear explanation with honest numbers is
the goal.

---

## 0. Your own measured numbers (memorise these)

Source: `training/results/dataset_stats_visdrone.json`, produced by
`training/scripts/prepare_data.py`. These are measurements from your data, not
from a paper. Use them everywhere.

| Quantity | Train | Val |
|---|---|---|
| Images | 6,471 | 548 |
| Objects (excluding ignored) | 343,204 | 38,759 |
| Ignored regions | 10,345 | 1,410 |
| Objects per image, mean | 53.0 | 70.7 |
| Objects per image, median | 42 | 65 |
| Objects per image, **max** | **902** | **317** |
| Median object size | 26.1 px | 22.8 px |
| 10th percentile object size | 10.0 px | 9.5 px |
| 90th percentile object size | 75.3 px | 58.4 px |
| Objects under 16 px | 26.0 % | 30.8 % |

"Object size" here means `sqrt(width x height)` in pixels. A 20x20 box and a
10x40 box both count as 20 px.

### Empty-tile fraction vs tile size

An *empty tile* is a tile of the uniform grid that contains no annotated
object. This fraction is the **ceiling on what DAT can save**. It is the single
most important number in the thesis.

| Tile size | Val (full split) | Train (subsample) |
|---|---|---|
| 128 px | 66.6 % | 74.3 % |
| 192 px | 49.3 % | 61.1 % |
| **256 px** | **37.2 %** | **51.1 %** |
| 384 px | 18.1 % | 32.5 % |
| 512 px | 6.6 % | 18.9 % |
| 640 px | 2.6 % | 9.9 % |

(All at 20 % overlap. The full-train measurement at 512 px in the JSON file is
21.8 %, slightly above the subsample figure — say which one you used in every
table.)

Read the table like this: **smaller tiles are better for small objects and also
waste more compute.** The two effects pull together, which is exactly why the
method has room to work. At your chosen 256 px, 37.2 % of val tiles are empty.

### Tiles per image

| Tile size | Val | Train |
|---|---|---|
| 256 px | ~26 | ~36 |
| 512 px | 7.8 | 11.9 |

The 512 px figures come straight from the JSON (`4275 / 548 = 7.80`,
`76773 / 6471 = 11.87`). You can check the arithmetic yourself: see Section 6.

### Success criteria, restated with your numbers

From `main.tex`, Section "Criteria for Success". Fix these before you run
anything.

| Aim | Criterion | With your numbers (256 px val) |
|---|---|---|
| Error decomposition | Stages account for the recall shortfall to within 5 % | — |
| Density network | Recall of occupied tiles >= 90 %, at <= 1/10 the cost of the detector pass it replaces | If the coarse pass is YOLOv8s at 640 (28.6 GFLOPs), your budget is **<= 2.9 GFLOPs** |
| DAT | Realise >= 2/3 of the empty-tile fraction as cost reduction, recall within 1.0 point of uniform tiling | Save **>= 24.8 %** of cost = success; 18.6–24.8 % = partial; **< 18.6 % = the claim failed** |
| Baseline | Reproduce the baseline to within 1.0 AP (`protocol.yaml`) | — |

A negative result that is measured honestly is a valid thesis outcome. The
thesis text already commits to reporting failure if it happens.

---

## 1. What object detection is

**Classification** answers "what is in this image?" — one label for the whole
image. Input: an image. Output: `"car"`.

**Detection** answers "what is in this image, and where?" Input: an image.
Output: a *list*, with one entry per object found.

Each entry has three parts:

| Part | Meaning | Example |
|---|---|---|
| **Bounding box** | A rectangle around the object | `(x1=412, y1=180, x2=435, y2=201)` |
| **Class label** | Which category | `car` |
| **Confidence score** | How sure the model is, 0 to 1 | `0.83` |

Two ways to write a box, and mixing them up is the classic first bug:

| Format | Meaning | Used by |
|---|---|---|
| `xyxy` | top-left corner, bottom-right corner | torchvision, `uavdet` internals |
| `xywh` | top-left corner, then width and height | COCO JSON, **VisDrone `.txt`** |
| `cxcywh` normalised | centre x, centre y, width, height, all divided by image size | **YOLO label files** |

A VisDrone line `412,180,23,21,1,4,0,0` is `xywh`. As `xyxy` that is
`(412, 180, 435, 201)`.

The detector emits far more raw boxes than there are objects — typically
thousands. Two things trim the list: a **score threshold** (drop boxes below,
say, 0.05) and **NMS** (Section 3).

---

## 2. IoU — and why it is brutal for tiny objects

**IoU** = *Intersection over Union*. It measures how well two boxes overlap.

```
IoU = area(A and B) / area(A or B)
```

IoU is 1.0 for identical boxes and 0.0 for boxes that do not touch. Evaluation
uses it to decide whether a predicted box *counts as* a ground-truth object.
The usual bar is IoU >= 0.5.

### The problem

IoU is a **ratio**, so a fixed pixel error hurts a small box far more than a big
one. Here is a square ground-truth box, and a prediction of the same size
shifted diagonally by a few pixels:

| GT box size | Shift (both axes) | IoU | Counts at 0.5? |
|---|---|---|---|
| 15 px | 1 px | 0.77 | yes |
| 15 px | 2 px | 0.60 | yes |
| 15 px | **3 px** | **0.47** | **no** |
| 15 px | 4 px | 0.37 | no |
| 100 px | 3 px | 0.89 | yes |
| 100 px | 20 px | 0.47 | no |

**A 3-pixel error on a 15 px object costs you as much as a 20-pixel error on a
100 px object.** That is the whole difficulty of this field in one line.

Worse: to count at IoU >= 0.75 (needed for AP75, see Section 4), a 15 px box
must be located to within about **1 pixel**. Annotation itself is not that
precise — one of your cited papers documents label noise in these datasets
(`labelnoise` in `references.bib`).

This is why a whole research branch replaces IoU during *training*: NWD
(`aitodv2`), RFLA (`rfla`), SimD (`sdla`). You do not need to implement these.
You need to know *why* they exist.

---

## 3. NMS — and why tiled detection needs merging

**NMS** = *Non-Maximum Suppression*. A detector fires many times on the same
object. NMS removes the duplicates.

The algorithm, per class:

1. Sort all boxes by score, highest first.
2. Take the top box. Keep it.
3. Delete every remaining box whose IoU with it exceeds a threshold (commonly
   0.5 or 0.7).
4. Repeat with the next surviving box.

You can read a 15-line reference implementation in
`uavdet/uavdet/tiling/merge.py`, function `nms`.

### Why tiling makes this harder

When you tile, each tile is detected independently, then all the boxes are
pooled into image coordinates. Two new problems appear:

**Problem A — duplicates in the overlap band.** Tiles overlap on purpose
(Section 6). An object in the overlap is found twice. Plain NMS handles this
fine: the two boxes have high IoU, one is suppressed.

**Problem B — objects cut by a tile seam.** If a tile edge runs through a car,
tile 1 reports the left half and tile 2 reports the right half. **These two
half-boxes have IoU near 0 with each other, so NMS keeps both.** One object
becomes two wrong boxes, and neither matches the full ground-truth box at
IoU 0.5. You lose the object *and* gain two false positives.

Your repository already implements three merge strategies for this
(`uavdet/uavdet/tiling/merge.py`):

| Strategy | What it does | Verdict in your own code comments |
|---|---|---|
| `nms` | plain IoU NMS | the strawman; keeps both halves |
| `nmm` | cluster on intersection-over-smaller instead of IoU | catches fragments, but a 10 px true positive inside a 24 px false positive is absorbed; measured as a **net loss** |
| `boundary_aware` | tags which box sides sit on an interior tile edge, stitches opposite fragments across the same seam into their union, then plain NMS | the default |

The important idea in `boundary_aware`: a box flush against the *image* border
is not truncated by tiling, so those sides are never flagged. Only *interior*
tile edges count.

---

## 4. AP, mAP, AP50, AP75, mAP50-95

### Precision and recall first

| Term | Question it answers | Formula |
|---|---|---|
| **Precision** | Of the boxes I predicted, how many were real? | TP / (TP + FP) |
| **Recall** | Of the real objects, how many did I find? | TP / (TP + FN) |

TP = true positive (a prediction that matched a ground-truth box at the IoU
threshold). FP = false positive. FN = false negative (a missed object).

Lowering the score threshold raises recall and lowers precision. So a single
precision number is meaningless without saying at which threshold.

### AP

**AP** = *Average Precision*. Sweep the score threshold from high to low. At
each step record (recall, precision). That traces a **precision-recall curve**.
AP is the area under it — one number summarising the whole trade-off.

COCO computes it with 101-point interpolation at recall levels
`0.00, 0.01, ..., 1.00`. Your `uavdet/uavdet/evaluation/coco_ap.py` does exactly
this, from scratch.

### The variants

| Name | Definition |
|---|---|
| **AP50** | AP computed with the match threshold at IoU >= 0.50 |
| **AP75** | AP at IoU >= 0.75 — a much stricter localisation bar |
| **AP** or **mAP50-95** or **AP@[.5:.95]** | Average of AP over 10 thresholds: 0.50, 0.55, 0.60, ..., 0.95 |
| **mAP** | *mean* AP — the "m" means averaged over classes. In practice "AP" and "mAP" are used interchangeably in COCO-style reporting; both are per-class AP averaged over classes |
| **AR** | Average Recall — the best recall achievable, ignoring precision |

The IoU thresholds live in your code as `IOU_THRESHOLDS` in
`uavdet/uavdet/evaluation/coco_ap.py`.

### Size-stratified AP

Your `protocol.yaml` fixes AI-TOD size bins, on `sqrt(area)` in pixels:

| Bin | Range | Share of val objects |
|---|---|---|
| very_tiny | 2–8 px | 6.0 % |
| tiny | 8–16 px | 24.8 % |
| small | 16–32 px | 37.7 % |
| medium | 32–64 px | 23.2 % |
| large | 64+ px | 8.2 % |

Report AP per bin. "Small objects are hard" is not a finding; "recall drops
from 0.62 to 0.19 between the 16–32 and 8–16 bins" is.

### CRITICAL: why VisDrone numbers look low, and why that is normal

You will train your model, see **AP around 0.20–0.40**, compare it to COCO
results of 0.50+, and think you broke something. **You did not.** Here is why.

Take a 15 px object. Suppose your detector is *good*: it locates every object to
within 2 pixels. From the table in Section 2, that gives IoU = 0.60.

Now count the thresholds in mAP50-95:

```
0.50  passes     0.75  fails
0.55  passes     0.80  fails
0.60  passes     0.85  fails
0.65  fails      0.90  fails
0.70  fails      0.95  fails
```

Three of ten thresholds pass. So even with **perfect recall and perfect
precision**, this detector scores **AP = 0.30**. The other seven thresholds are
mathematically unreachable at that object size.

On COCO, where objects are far larger, a 2-pixel error is nothing and all ten
thresholds pass. The gap is caused by object size, not by model quality.

For calibration, these are the figures already cited in your Chapter 1
(all reported on the 0–100 scale):

| Result | Dataset | AP |
|---|---|---|
| Best published, 2022 (`aitodv2`) | AI-TOD-v2 | 24.7 |
| Best published, 2025 (`domedetr`) | AI-TOD-v2 | 34.6 |
| Dome-DETR *as reproduced by* `d3rdetr` | AI-TOD-v2 | 28.7 |
| Faster R-CNN, ResNet-50 (`plusnet`) | SODA-D | 28.9 |
| PLUSNet, ResNet-50 (`plusnet`) | SODA-D | 32.0 |
| Recent query-based detectors | COCO | 50+ |

**The world record on tiny-object detection is 34.6 AP.** Your 0.25 is not a
failure. Say this explicitly in your report, with the arithmetic above, so your
reader does not make the same mistake.

Note the third row: D³R-DETR attains 33.3 AP, improving over its
re-implemented Dome-DETR baseline (28.7 AP) by 4.6 points at the same
backbone.

### Scale trap

Papers report AP on **0–100**. Ultralytics prints it on **0–1**. `0.31` and
`31.0` are the same number. Pick one, state it in every table caption, and
never mix them.

### FPPI

**FPPI** = *false positives per image*. **Recall at fixed FPPI** answers: at an
alert rate a human operator can actually triage, what fraction of objects do we
find? Your `protocol.yaml` fixes targets of 0.5 and 1.0 FPPI; the implementation
is `recall_at_fppi` in `uavdet/uavdet/evaluation/metrics.py`. For a search task
this is more meaningful than AP, and it is class-agnostic by default — "is
there a person here" matters, the class head does not.

### Class imbalance warning

Val has 14,064 cars and 251 buses. mAP averages over classes equally, so a
per-class AP computed from 251 instances is noisy and will bounce between runs.
Report per-class instance counts next to per-class AP.

---

## 5. Why small objects are hard

### Reason 1: there is not enough information

A 15x15 px patch has 225 pixels. At that size the object has no texture, no
internal parts, no readable shape. A pedestrian and a post look alike. This is
a hard floor — no architecture fixes it.

### Reason 2: the backbone throws resolution away

A CNN **backbone** (the feature-extraction body of the network) downsamples as
it goes deeper. **Stride** is the accumulated downsampling factor: stride 8
means one output cell covers an 8x8 pixel region of the input.

A **feature pyramid (FPN)** keeps several depths and detects at all of them, so
that small objects can be found at shallow, high-resolution levels and large
objects at deep, low-resolution ones. The levels are named P2...P5:

| Level | Stride | Grid at 640 input | Cells | Smallest object it can represent |
|---|---|---|---|---|
| P2 | 4 | 160 x 160 | 25,600 | ~8 px |
| **P3** | **8** | **80 x 80** | **6,400** | **~16 px** |
| P4 | 16 | 40 x 40 | 1,600 | ~32 px |
| P5 | 32 | 20 x 20 | 400 | ~64 px |

**YOLOv8 detects at P3, P4, P5 only.** Total prediction cells at 640 input:
`6400 + 1600 + 400 = 8,400`.

Adding P2 gives `25,600 + 8,400 = 34,000` cells — **four times more**. That is
why P2 is expensive, and why almost every paper in this area either adds P2 or
argues about it. Your Chapter 1 defines it exactly this way: P2 is "the only
level that still has the resolution to represent" objects of 10–20 px.

### Reason 3: the arithmetic of a downscaled frame

Take a typical VisDrone val image: **1360 x 765**, the most common size (408 of
548 images). Feed the whole frame to a 640 px network:

```
scale        = 640 / 1360 = 0.47
median object = 22.8 px  ->  22.8 x 0.47 = 10.7 px at the network input
at P3 stride 8:  10.7 / 8 = 1.3 cells
```

**The median VisDrone object occupies 1.3 cells at the network's finest
detection level.** It is effectively invisible. This is the single number that
justifies the whole thesis. Compute it for your exact configuration and put it
in Chapter 3.

### Reason 4: the training signal is weak

Fewer pixels means fewer positive samples assigned to the object during
training, so the loss barely notices when a tiny object is missed. This is what
the label-assignment branch (NWD, RFLA, SimD) attacks. Out of scope for you, but
know the name.

### What you do about it

You do not fix the backbone. You **magnify the input** by tiling. That is
Section 6.

---

## 6. Tiling / SAHI — the core technique

**SAHI** = *Slicing Aided Hyper Inference* (`sahi` in `references.bib`). Cut the
frame into overlapping tiles. Run the detector on each tile. Merge. Optionally
also run one pass on the whole frame.

### The arithmetic that makes it work

The detector always resizes its input to a fixed size (`imgsz`, typically 640).
A smaller tile therefore gets a **larger magnification**:

```
magnification = network input / tile size
object size at the network = real object size x magnification
```

For your median val object of 22.8 px (round to 23 px), with a 640 px network:

| Input to detector | Magnification | 23 px object arrives at | Cells at P3 (stride 8) |
|---|---|---|---|
| Whole 1360 px frame | 0.47x | **10.7 px** | 1.3 |
| 512 px tile | 1.25x | 28.4 px | 3.6 |
| **256 px tile** | **2.50x** | **57.0 px** | **7.1** |
| 128 px tile | 5.00x | 114 px | 14.3 |

**This is the sentence to memorise: a 256 px tile presents a 23 px object to a
640 px network at about 57 px — a size the detector is actually good at.** Your
Chapter 1 uses exactly this figure.

A 57 px object is a *normal* object. The detector was designed for those. That
is the whole trick: tiling does not make the detector smarter, it makes the
problem look like the one the detector was trained on.

The floor is at the bottom of the table too. From `uavdet/uavdet/detector.py`:
below a certain effective size "the object is simply gone (sub-stride)". Do not
expect tiling to rescue an object that arrives under ~8 px.

### Overlap, and why you need it

Tiles are placed with a **stride** smaller than the tile size:

```
stride  = tile x (1 - overlap)
overlap_px = tile - stride
```

At 256 px with 20 % overlap: `stride = 205 px`, `overlap = 51 px`.

An object is **guaranteed** to fit whole inside at least one tile only if it is
narrower than the overlap band. At 256/20 %, that guarantee covers objects up to
51 px. Your val p90 object size is 58.4 px — so roughly **10 % of val objects
are too large for the 20 % overlap guarantee at 256 px** and may be cut by every
tile they touch. That is what `boundary_aware` stitching in Section 3 is for.
Measure this; do not assume it.

More overlap = safer merging, more tiles, more cost. Your `evaluate_tiling.py`
already sweeps three DAT operating points at overlap 0.05, 0.10, 0.20 (`lean`,
`balanced`, `safe(+explore)`).

### Counting the tiles, by hand

For a 1360 x 765 image with 256 px tiles at 20 % overlap (stride 205):

```
x starts: 0, 205, 410, 615, 820, 1025   -> 1025+256=1281 < 1360, snap one flush at 1104  -> 7
y starts: 0, 205, 410                   -> 410+256=666  < 765,  snap one flush at 509   -> 4
tiles = 7 x 4 = 28
```

The last tile in each row is snapped flush to the edge rather than left ragged,
so every forward pass has the same shape. This is what `_starts()` in
`uavdet/uavdet/tiling/uniform.py` does, and it is what SAHI does.

Your measured val average is **~26 tiles per image** (some val images are
960x540, which needs fewer). At 512 px the same arithmetic gives
`4 x 2 = 8` tiles, and your measured val average is **7.8**. The arithmetic and
the measurement agree — good sanity check to include in the report.

### The cost

**26 forward passes instead of 1.** That is the price.

YOLOv8s costs about **28.6 GFLOPs** at 640x640 (the figure Ultralytics reports;
it is also the constant documented in `uavdet/uavdet/cost.py`).

| Policy | Passes per frame | GFLOPs per frame |
|---|---|---|
| Full frame at 640 | 1 | 28.6 |
| Uniform 512 px grid | ~8 | ~229 |
| **Uniform 256 px grid** | **~26** | **~744** |

To sustain the thesis budget of 20 FPS, the 256 px grid needs about
`744 x 20 = 14,900 GFLOPs/s` of *sustained* throughput. That is the number that
makes this an engineering problem and not just an accuracy problem.

And 37.2 % of those 26 tiles contain nothing. That is ~10 wasted forward passes
per frame, or ~277 wasted GFLOPs. **DAT exists to recover them.**

### Tiled training, not just tiled inference

From your own `train.py` docstring, and from the SAHI paper: slicing at
inference alone gains **5.1–6.8 AP**; slicing at inference *plus* fine-tuning
the model on slices gains **12.7–14.5 AP**. Roughly double.

The reason: a detector trained on whole 1360 px frames has never seen an object
at the scale a tile presents it at. So **train on tiles**. This is a default in
your repo, not an option.

---

## 7. Density estimation — the actual contribution

### The idea, borrowed from crowd counting

Crowd counting does not detect individual people. It predicts a **density map**:
a small grid where each cell holds "how much object mass is here". Sum the grid
and you get the count. The network never has to say *what* anything is.

You are borrowing the formulation but using it for **tile selection**, not
counting.

### Why "where" is much cheaper than "what"

| | Detector | Density network |
|---|---|---|
| Output per cell | 4 box coordinates + 10 class scores, for every anchor | **1 number** |
| Output grid at 640 in | 8,400 cells across P3/P4/P5 | e.g. 43 x 24 = ~1,000 cells |
| Needs high resolution? | Yes — that is the whole problem | **No** — a blob is a blob |
| Needs a deep backbone? | Yes, for semantics | **No** — "is there stuff here" is a low-level texture question |
| Needs NMS? | Yes | No |
| Tolerates error? | No — 3 px kills a 15 px box | **Yes** — you only need the right 32 px cell |

That last row is the key insight. The detector must be accurate to 2 pixels. The
density network only has to be accurate to a 32 px cell. **You are solving a
1,000x easier problem, so you can use a 100x smaller network.**

### Building the ground truth: Gaussian splatting

For each training image:

1. Choose a cell size. Your `DATConfig.grid_cell_px` default is **32 px**. A
   1360 x 765 image becomes a `43 x 24` grid (1,032 cells).
2. Start with a grid of zeros.
3. For each annotated box, find its **centre**, work out which cell it lands in,
   and add 1.0 to that cell.
4. Blur the grid with a Gaussian filter. Your `smooth_sigma_cells` default is
   **1.6 cells**.

Why blur? Without it, the target is a field of isolated spikes and the network
cannot learn a smooth function of position. The blur also means a prediction one
cell off is only slightly wrong, not completely wrong. And blurring **preserves
the sum**, so the grid still totals the object count.

You can read the reference implementation in `build_density_map()` in
`uavdet/uavdet/tiling/density.py`. It currently splats *coarse detections*
weighted by score (the ClusDet-style approach); your job is to replace that
whole coarse detector pass with a trained network that predicts the same map
directly.

### Training it

**Loss: MSE (mean squared error)** between the predicted grid and the target
grid. That is it. This is regression, not classification, not detection.

Two practical notes:

- The target is mostly zeros. Multiply the loss by a weight on non-zero cells,
  or the network learns to output all zeros (which already gives low MSE).
- Evaluate with the metric you actually care about — **recall of occupied
  tiles** — not with MSE. Your success criterion is ">= 90 % of occupied tiles
  recovered". MSE and tile recall are not the same thing and can move in
  opposite directions.

### The threshold, and the asymmetry

After prediction, threshold the map to choose tiles. `DATConfig` uses
`max(abs_thresh, rel_thresh x map_max)`, then dilates by a safety margin
(`dilate_cells = 2`).

The two errors are **not** symmetric:

| Error | Cost |
|---|---|
| False positive (run a tile that was empty) | You wasted one forward pass. Some of the saving is lost. |
| False negative (skip a tile that had objects) | **Those objects are gone forever.** No later stage can recover them. |

So bias toward over-selecting. Report a **curve of recall against cost**, not
one point — the thesis explicitly commits to this. The `explore_stride_tiles`
knob in `DATConfig` adds a sparse scan of unselected area as insurance against a
cluster the density step missed entirely.

### The honesty rule

From `uavdet/uavdet/cost.py`, first line:

> **The coarse pass counts.** A DAT number that omits its own coarse pass is not
> a saving, it is an accounting error, and the reviewer will find it.

The density network's own GFLOPs go into DAT's total. So does SAHI's optional
full-image pass, for the baseline. No exceptions.

### Ablation you owe the thesis

`main.tex` commits to comparing density backbones of increasing cost:
a purpose-built CNN, a pretrained ResNet-18, and a pretrained ViT-Tiny, against
the detector-pass baseline it replaces, reported on **both** tile recall **and**
GFLOPs. Build the cheap one first. If it hits 90 % tile recall, you may not need
the others.

---

## 8. YOLO and Ultralytics

### What a YOLO model is

YOLO = "You Only Look Once". A **one-stage** detector: one forward pass produces
boxes and classes directly, no separate region-proposal step. (Faster R-CNN is
**two-stage**: propose regions, then classify them. It is usually a little more
accurate and clearly slower.)

**Ultralytics** is the Python package that ships YOLOv8 and later. Model sizes
go `n < s < m < l < x`. **You are using `yolov8s`** — small, ~28.6 GFLOPs at
640, a sensible accuracy/cost point for a student project on Colab.

```python
from ultralytics import YOLO
model = YOLO("yolov8s.pt")                     # pretrained on COCO
model.train(data="visdrone.yaml", imgsz=640, epochs=100, batch=16)
results = model.predict("frame.jpg", imgsz=640, max_det=1000)
```

### Directory layout it expects

Ultralytics finds labels by **string-replacing `/images/` with `/labels/`** in
the image path. Get this wrong and it silently trains on zero labels.

```
datasets/visdrone_tiles/
├── images/
│   ├── train/   0000001_00_0.jpg
│   └── val/     0000002_00_0.jpg
└── labels/
    ├── train/   0000001_00_0.txt     <- same stem, .txt
    └── val/     0000002_00_0.txt
```

### The data YAML

```yaml
path: /kaggle/working/datasets/visdrone_tiles   # root
train: images/train                             # relative to path
val: images/val
names:
  0: pedestrian
  1: people
  2: bicycle
  3: car
  4: van
  5: truck
  6: tricycle
  7: awning-tricycle
  8: bus
  9: motor
```

### The label format

One line per object. Five values, space-separated:

```
<class> <cx> <cy> <w> <h>
```

- `class` is a **0-based integer index** into `names`.
- `cx cy w h` are the box **centre** and size, **normalised by the image size**,
  so every value is between 0 and 1.
- An image with no objects gets an **empty `.txt` file** (or no file at all) —
  not a file containing `0`.

Conversion from VisDrone, for a tile of size `T` with the box already in tile
coordinates as `x, y, w, h`:

```
class = visdrone_category - 1        # VisDrone 1..10  ->  YOLO 0..9
cx = (x + w/2) / T
cy = (y + h/2) / T
nw = w / T
nh = h / T
```

**The `-1` is mandatory.** VisDrone uses category ids 1–10; YOLO uses 0–9. Skip
it and every class is shifted by one, `motor` becomes out of range, and your AP
will be near zero for a reason that has nothing to do with your method.

### Key training arguments

| Argument | What it does | Suggestion for you |
|---|---|---|
| `imgsz` | Network input edge. Tiles are resized to this. | `640`. Fix it and never change it between compared runs. |
| `epochs` | Passes over the dataset | Start at 50. Watch the val curve. |
| `batch` | Tiles per optimiser step | `16` on a Colab T4; `-1` lets Ultralytics auto-pick |
| `workers` | Dataloader processes | `2` on Kaggle/Colab. Higher often crashes there. |
| `resume` | Continue from `last.pt` after a crash | `model = YOLO("runs/detect/train/weights/last.pt"); model.train(resume=True)` |
| `device` | GPU index | `0` |
| `patience` | Early-stop after N epochs with no improvement | `20` |
| `cache` | Hold images in RAM | leave off; tiles are many |
| `project`, `name` | Where results go | set them, or runs pile up as `train`, `train2`, `train3` |

Colab and Kaggle sessions die. **Always plan for `resume`.** Write checkpoints
to Drive or to a Kaggle dataset, not to the ephemeral disk.

### `max_det` at inference — do not skip this

`max_det` caps how many boxes a single inference call may return. Defaults:

| Framework | Default cap | Effect on your VisDrone val |
|---|---|---|
| torchvision (`box_detections_per_img`) | **100** | ~**11 %** of val objects are unreachable — you cannot detect them no matter how good the model is |
| Ultralytics (`max_det`) | **300** | only **0.09 %** unreachable |

Your val images hold a mean of 70.7 objects and a max of 317. Your train images
go up to **902**. A cap of 100 is a silent 11-point recall ceiling.

Rules:

- Whole-frame inference on VisDrone: raise `max_det` to **1000** or more.
- Per-tile inference: 300 is fine per tile, but the **merged** total must not be
  capped. `MergeConfig.max_detections` in `uavdet` defaults to 2000.
- Evaluation: your `coco_ap.py` uses `max_dets=1500` by default, following
  AI-TOD's AR_1500 convention rather than COCO's 100. Keep it.

Note your current `training/scripts/train.py` uses **torchvision** Faster R-CNN,
not Ultralytics. If you keep that path for the two-stage reference point, set
`box_detections_per_img` explicitly.

---

## 9. VisDrone specifics

### The annotation file

One `.txt` per image, matching stem, in `annotations/`. One object per line,
comma-separated, **eight fields**:

```
bbox_left, bbox_top, bbox_width, bbox_height, score, category, truncation, occlusion
```

| Field | Meaning |
|---|---|
| `bbox_left`, `bbox_top` | Top-left corner, in **pixels** |
| `bbox_width`, `bbox_height` | Size, in **pixels** |
| `score` | **0 = IGNORED region. 1 = evaluate this box.** Not a confidence. |
| `category` | 0–11, see below |
| `truncation` | 0 = none, 1 = partly outside frame, 2 = heavily |
| `occlusion` | 0 = none, 1 = 1–50 % hidden, 2 = 50–100 % hidden |

Files may be UTF-8 with BOM and may have trailing commas. Your parser
(`uavdet/uavdet/adapters/visdrone.py`) already handles both:
`encoding="utf-8-sig"` and `line.strip().rstrip(",")`.

### The classes

| id | name | Train count | Val count |
|---|---|---|---|
| 0 | **ignored regions** — not a class | — | — |
| 1 | pedestrian | 79,337 | 8,844 |
| 2 | people | 27,059 | 5,125 |
| 3 | bicycle | 10,480 | 1,287 |
| 4 | car | 144,866 | 14,064 |
| 5 | van | 24,956 | 1,975 |
| 6 | truck | 12,875 | 750 |
| 7 | tricycle | 4,812 | 1,045 |
| 8 | awning-tricycle | 3,246 | 532 |
| 9 | bus | 5,926 | 251 |
| 10 | motor | 29,647 | 4,886 |
| 11 | **others** — not evaluated | — | — |

"pedestrian" = a person standing or walking. "people" = a person in any other
pose. Ten evaluated classes: **ids 1 to 10**.

### Ignored regions — handle them or your numbers are wrong

A box is ignored if **`score == 0` OR `category` is 0 or 11**.

Your val split has **1,410** ignored regions; train has **10,345**.

These are areas the annotators chose not to label — a distant crowd, a
reflection, a car park too far away to annotate reliably. They contain objects
that are *not* in the ground truth.

**The correct handling: a detection landing inside an ignored region is neither
a true positive nor a false positive. It is dropped from the evaluation
entirely.**

| Handling | What happens |
|---|---|
| Correct: mark as `iscrowd=1` in COCO | Detections inside are dropped from the PR curve |
| Wrong: delete the ignored boxes | Real objects inside them become false positives. Precision falls, **AP falls**. |
| Wrong: treat them as normal objects of class 0 or 11 | You train on an 11- or 12-class problem and corrupt the class mapping |

Your `visdrone_to_coco()` already does this correctly, writing ignored boxes as
`iscrowd=1`, and `keep_ignored_as_crowd=False` exists only to *reproduce* the
common incorrect behaviour on purpose. Your own adapter docstring notes that
papers differ on this — which is itself part of the protocol drift your thesis
documents. Say in your report which convention you used.

For **training**, ignored regions are different again: do not use them as
positives, and ideally exclude the loss inside them so the model is not punished
for detecting real objects there. Your `train.py` currently separates them
(`_load_ann` returns `ignore` separately) — check how that list is used before
you rely on it.

### Splits

| Split | Images | Notes |
|---|---|---|
| train | 6,471 | train here |
| **val** | **548** | **your evaluation split**, per `protocol.yaml` |
| test-dev | 1,610 | labels ARE public — usable locally |
| test-challenge | — | labels withheld, server open only during the challenge |

Note: `main.tex` currently says the VisDrone server is closed. Your
`training/README.md` records that as an error to fix — test-dev labels are
published and can be evaluated locally.

---

## 10. Cost: GFLOPs, FPS, latency

| Term | Definition | Unit |
|---|---|---|
| **FLOP** | one floating-point operation | — |
| **GFLOPs** | 10^9 FLOPs. For a model, the work in **one forward pass**. | per pass |
| **Latency** | time for one frame, start to finish | ms |
| **FPS** | frames per second = `1000 / latency_ms` | 1/s |
| **Throughput** | frames per second with batching — **higher than 1/latency**; do not confuse them | 1/s |
| **Parameters** | number of learned weights. Drives memory, **not** compute. | count |
| **FP16 / half precision** | 16-bit floats. Roughly 2x faster on suitable hardware, negligible accuracy loss for inference. | — |

### Cost scales with pixel count

Convolution work is proportional to the number of input pixels. Pixels go as the
**square** of the edge length. So:

| Input | Relative pixels | Relative cost |
|---|---|---|
| 320 | 0.25x | 0.25x |
| 640 | 1x | 1x |
| 1280 | 4x | 4x |

**Doubling the input edge quadruples the cost.** This is why you cannot simply
raise resolution to solve small objects — and it is the constraint that makes
the whole thesis necessary. Your Chapter 1 states it as "roughly quadratically
with the input edge length".

`uavdet/uavdet/cost.py` reports three units deliberately:

| Unit | When it is the right unit |
|---|---|
| `passes` | when every pass uses the same network input — then the count *is* the cost |
| `input_pixels` | when the coarse pass runs at a smaller input than the fine tiles (what DAT actually wants) |
| `gflops` | `input_pixels` x a per-megapixel backbone constant |

The file also warns: wall-clock from the mock detector is **not** a proxy for
real cost, because the mock does no convolution. Only quote wall-clock once a
real backbone is wired in.

### Why the density network must be cheap

Suppose uniform 256 px tiling costs **744 GFLOPs** per frame. DAT skips the
empty 37.2 % and adds a density pass:

| Density network cost | Detector work after skipping | Total | Saving vs 744 |
|---|---|---|---|
| 2.9 GFLOPs (the 1/10 budget) | 467 | 470 | **37 %** |
| 28.6 GFLOPs (a full YOLOv8s coarse pass) | 467 | 496 | 33 % |
| 150 GFLOPs | 467 | 617 | 17 % — **below the 18.6 % failure line** |
| 280 GFLOPs | 467 | 747 | **worse than doing nothing** |

The table is the argument in one place. **If deciding costs as much as doing,
the method is pointless.** This is exactly why the thesis states that a density
network that matches the detector pass on accuracy but not on cost is reported
as a **negative result**.

### Your operating budget

`main.tex` fixes it: **>= 20 FPS on a Jetson Orin Nano at FP16**. That is
<= 50 ms per frame. Accuracy obtained outside that envelope does not count as a
gain.

Device measurement is a **stretch objective**. If you have no Jetson, the thesis
already permits reporting GFLOPs and tiles-per-image, with latency measured on
the training accelerator and the device measurement deferred. Do that, and say
so.

`protocol.yaml` also fixes the measurement procedure: batch size 1, 50 warm-up
iterations, 200 measured iterations, same machine for every method. Follow it.
The first iterations after loading a model are always slow (kernel compilation,
memory allocation) — that is what the warm-up is for.

---

## 11. Common mistakes that will cost you days

### Evaluation

1. **Tuning on the evaluation split.** `protocol.yaml` fixes `val` (548 images)
   as the evaluation split. If you pick thresholds, tile sizes, or epoch counts
   by looking at val AP, your final val AP is no longer an honest estimate. Carve
   a held-out slice of train for tuning, or use test-dev (labels are public).

2. **Forgetting ignored regions.** 1,410 in val. Delete them and detections
   inside become false positives, dragging AP down for no reason. Use
   `iscrowd=1`.

3. **Not raising `max_det`.** torchvision's default of 100 puts an 11 % ceiling
   on val recall before your model does anything. Your images hold up to 317
   objects (val) and 902 (train).

4. **Mixing AP scales.** `0.31` and `31.0`. State the scale in every caption.

5. **Panicking at 0.25 AP.** Re-read Section 4. World record on tiny objects is
   34.6. Explain the arithmetic in your report instead of apologising for the
   number.

6. **Comparing against published numbers as if they were baselines.** Your own
   Chapter 1 shows a 4.6-point gap between a paper's number and an immediate
   successor's reproduction. The thesis commits to re-measuring under one fixed
   protocol. Published numbers are context, not baselines.

### Tiling

7. **Keeping tile-boundary slivers as real objects.** When you crop a tile, a
   box clipped at the edge becomes a 2 px wide fragment. Train on that and you
   teach the model that 2 px slivers are cars. `train.py` filters with
   `(b[:,2]-b[:,0] > 2) & (b[:,3]-b[:,1] > 2)` after clipping. Keep that filter,
   and consider a stricter rule (drop a box that lost more than 50 % of its
   area).

8. **Dropping all empty tiles from training.** Tempting — 51 % of train tiles at
   256 px are empty. But a model that never sees background never learns to
   output nothing, and false positives explode at inference. `train.py` uses
   `empty_keep_prob = 0.1`. Keeping all of them wastes most of the epoch on sky.
   Both are protocol choices; record whichever you use.

9. **Plain NMS across tiles.** An object cut by a seam becomes two half-boxes
   with IoU ~ 0, so NMS keeps both. Use `boundary_aware`.

10. **Changing `imgsz` or tile size between compared runs.** Then you are
    measuring the configuration change, not your method. `protocol.yaml` exists
    to stop this.

11. **Retuning anchors for one method only.** `build_model()` in `train.py`
    deliberately does *not* retune anchor sizes for small objects, and the
    docstring says why: it is a known large win, so applying it to only one side
    of the comparison makes the comparison meaningless. If you retune, retune
    everywhere and record it.

### DAT specifically

12. **Not counting the coarse pass.** The first rule in `cost.py`. Report the
    density network's GFLOPs inside DAT's total, every time.

13. **Not reporting the coverage ceiling.** `region_coverage()` in
    `density.py` gives the fraction of ground-truth objects whose centre fell
    inside some selected tile. That is DAT's hard recall ceiling. Report it —
    the thesis explicitly commits to doing so.

14. **Reporting one operating point instead of a curve.** The criterion is
    "recall against cost", plural points. `evaluate_tiling.py` already builds
    three (`lean`, `balanced`, `safe(+explore)`).

15. **Tuning the density threshold to make one number look good.** The
    threshold moves you along the recall/cost curve. Show the curve.

### Process

16. **Editing `protocol.yaml` after you have results, without a commit
    message.** The README makes this the required discipline: fill the `null`
    fields, set `frozen_on`, commit **before** the first real run. `train.py`
    refuses to run against an unfrozen protocol unless you pass
    `--allow-unfrozen`.

17. **Training on Colab without planning for a crash.** Sessions die. Use
    `resume=True` and write checkpoints somewhere persistent.

18. **Running full VisDrone train before a smoke test.** `train.py --smoke`
    runs 20 images for 1 epoch. Use it every time you change the data pipeline.
    A bad class mapping costs you 20 seconds to find this way and 6 hours the
    other way.

19. **Quoting wall-clock from the mock detector.** `uavdet`'s synthetic detector
    does no convolution. Its timings measure the harness.

---

## 12. Glossary

| Term | Meaning |
|---|---|
| **Anchor** | A predefined reference box of fixed size and shape, placed at every grid cell. The network predicts an offset from it. YOLOv8 is *anchor-free* — it predicts box edges from the cell directly. |
| **AP** | Average Precision. Area under the precision-recall curve. Reported 0–1 (Ultralytics) or 0–100 (papers). |
| **AP50 / AP75** | AP computed at an IoU match threshold of 0.50 / 0.75. |
| **AR** | Average Recall. Best achievable recall, ignoring precision. |
| **Backbone** | The feature-extraction body of the network (e.g. ResNet-18, CSPDarknet). Takes pixels, produces feature maps. |
| **Batch** | Number of samples processed per optimiser step. |
| **Epoch** | One full pass over the training set. |
| **FPN** | Feature Pyramid Network. Detects at several resolutions so both small and large objects have a suitable level. |
| **FPPI** | False Positives Per Image. "Recall at 1.0 FPPI" = what fraction we find while averaging one false alarm per frame. |
| **GFLOPs** | 10^9 floating-point operations — the work in one forward pass. |
| **Inference** | Running a trained model to get predictions. No gradients, no weight updates. |
| **IoU** | Intersection over Union. Overlap of two boxes, 0 to 1. |
| **Latency** | Time to process one frame, in ms. `FPS = 1000 / latency`. |
| **mAP** | mean Average Precision — AP averaged over classes. Often used interchangeably with "AP". |
| **mAP50-95** | AP averaged over IoU thresholds 0.50 to 0.95 in steps of 0.05. The headline COCO metric. |
| **NMS** | Non-Maximum Suppression. Removes duplicate boxes by score + IoU. |
| **NMM** | Non-Maximum Merging. NMS variant clustering on intersection-over-smaller. Measured as a net loss at these object sizes. |
| **P2 / P3 / P4 / P5** | FPN levels at stride 4 / 8 / 16 / 32. P2 is the highest resolution and the most expensive. YOLOv8 uses P3–P5. |
| **SAHI** | Slicing Aided Hyper Inference. Detect on overlapping tiles at native resolution, then merge. |
| **Stride** | Accumulated downsampling factor. Stride 8 = one feature cell covers 8x8 input pixels. |
| **Tile** | A crop of the frame that gets its own detector forward pass. Yours are 256 px at 20 % overlap. |
| **DAT** | Density-Adaptive Tiling — this thesis's method. |
| **Empty-tile fraction** | Share of uniform-grid tiles containing no annotated object. 37.2 % on val at 256 px. The ceiling on DAT's saving. |
| **Occupied-tile recall** | Fraction of tiles containing >= 1 object that the density network marks for detection. Must be >= 90 %. |
| **Ignored region** | A VisDrone box with `score = 0` (or category 0 / 11). Detections inside count as neither TP nor FP. |
| **TIDE** | An error-decomposition toolbox. Splits detection errors into localisation, classification, duplicate, background, missed. Basis for Aim 1. |

---

## 13. Suggested order of work

1. Freeze `protocol.yaml`. Fill every `null`, set `frozen_on`, commit. Before
   any run.
2. Re-run `prepare_data.py --tile 256` so the headline empty-tile number in the
   thesis comes from the full split at the tile size you actually use.
3. Build the tile dataset in YOLO format. Verify by rendering 20 random tiles
   with their labels drawn on. **Look at them with your eyes.** Ninety percent
   of data-pipeline bugs are visible in ten images.
4. Train YOLOv8s on 256 px tiles. Smoke test first.
5. Evaluate the uniform-tiling baseline. Record AP, AP per size bin,
   recall@FPPI, tiles/image, GFLOPs/image. This is the number DAT must beat on
   cost while matching on recall.
6. Run the TIDE-style error decomposition (`error_decomposition()` in
   `uavdet/uavdet/evaluation/metrics.py`) — that is Aim 1, and it is separately
   reportable even if DAT does not work out.
7. Build and train the density network. Evaluate on **occupied-tile recall** and
   **GFLOPs**, against the detector-pass baseline it replaces.
8. Wire it into DAT. Sweep the threshold. Plot recall against cost.
9. Write it up, including whatever failed. The thesis already commits to
   reporting failure as a result.

Steps 5 and 6 alone are a complete, defensible report. Everything after that is
upside.
