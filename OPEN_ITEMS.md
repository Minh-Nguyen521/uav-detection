# OPEN ITEMS

## (a) Claims that could not be verified

1. **Empty-tile statistics (37.2% / 51.1% etc.)** — pilot measurements attributed to the author's own pilot on VisDrone; I could not re-run them. Kept as measured, flagged as author-owned.
2. **Tiles per image (~26 at 256 px, 7.8 at 512 px; "36 tiles" on train)** — the 36-tile train figure is subsample-based; marked \todo{verify on the full split}.
3. **Median object 22.8 px / 90th-percentile 58.4 px on VisDrone val** — author pilot figures; not independently verified.
4. **Ignore-region counts (1,410 / 10,345)** — do not appear in the current text; if reintroduced, verify against the dataset first.
5. **"Recall falls from 0.62 to 0.19 between the 16–32 and 8–16 bins"** — reads like an unpublished result; marked \todo{verify: cite a published size-stratified result or delete}.
6. **~11% of validation objects beyond a 100-detection cap** — marked \todo{verify: measured on the dataset}.
7. **"0.09 percent affected by Ultralytics' 300 cap"** — unverified small figure kept as author pilot; check.
8. **Density-network GFLOPs estimates (tiny 1–3, ResNet-18 10–15, ViT-Tiny 5–8)** — design estimates, labelled as such ("to be measured") in the backbone table.
9. **B21 audit residuals**: I verified against arXiv abstract pages: visdrone (TPAMI 2022, 44(11):7380–7399), aitod (ICPR 2021), aitodv2 (ISPRS 190:79–93, 2022; 752,745 instances per Dome-DETR's description — could not open Xu et al.'s own table directly), soda (TPAMI 45(11), 2023), coco, fasterrcnn, fpn, detr, rtdetr (CVPR 2024), cbam, rfla (ECCV 2022), sdla (IROS 2024), clusdet (ICCV 2019), sahi (ICIP 2022), tide (ECCV 2020), domedetr (ACM MM 2025, 101–110), d3rdetr/lafyolo/lafcomposition/adaptivesahi/roigatesahi/dynamictiling (arXiv IDs as listed), altitudetiling (OCEANS 2025 Brest, pp. 1–9), lafyolo/yoloedge (Electronics 14(3):638, 2025). Venue details of plusnet (arXiv 2504.20602), labelnoise (arXiv 2401.08056), sodsurvey2025 (Int. Sys. w/ Appl. 27:200561) were not re-verified against publisher pages this session.

## (b) \todo{} inserted in the text

1. `main.tex` (Constraints on Computation): **\todo{author decision: target frame rate for survey missions}** — a numeric frame-rate target is deferred; the budget is currently expressed per pass/frame without one.
2. `chapter2.tex` (detection caps): **\todo{verify: proportion of validation objects beyond a 100-detection cap, measured on the dataset}**.
3. `chapter2.tex` (size-stratified AP): **\todo{verify: cite a published size-stratified result supporting this bin-recall drop, or delete}**.
4. `chapter2.tex` (tile generation): **\todo{verify: training tile counts on the full split}** (the 36-tiles figure).
5. Pre-existing `chapter2.tex` comment TODOs: a citation for density-map crowd counting (no bib entry), and a TIDE-specific error-category reference beyond `tide`.

## (c) Default decisions the author should confirm

1. **A2**: tau* and all tuning now use **VisDrone test-dev (1,610 images)**; val (548 images) is evaluation-only. Confirm this split policy.
2. **A3**: budget wording — no numeric FPS target; primary cost = GFLOPs + tiles per image; frame latency = density + K passes + merging; device latency a stretch objective; LAF-YOLOv10's 24.3 FPS retained only as device calibration with its accuracy regression noted.
3. **A7**: took option (b)-leaning restatement — 34.6 (Dome-DETR-L) vs 28.7 (HGNetv2-B0 re-implementation) is presented as configuration difference, not irreproducibility; matched-setting comparison quoted as D³R-DETR 31.3 vs 28.7 (+2.6).
4. **A9/C24 design choices**: tile-size rule (discrete set {256, 384, 512}, choose max t with median predicted size × imgsz/t ≥ 32 px, ablated vs fixed 256); exploration scan default off, 64-px stride, cost always in total; coarse-pass reference 28.6 GFLOPs @640 (73 @1024 as sensitivity); random-K and oracle-K baselines included; aggregation-rule ablation (sum/mean/clipped sum) added.
5. **C22**: stub chapters 4 and 5 added with pre-registered empty tables (baseline, density ablation, DAT end-to-end) and a-priori limitations; abstract restored as proposal-state text. Confirm you want the stubs rather than a shorter outline.
6. **C23**: `\renewcommand{\todo}[1]{[TODO: #1]}` was defined inline after todonotes so todos render as plain bracketed text (template forbids colored boxes; the preamble neutralises formatting). Adjust if you prefer margin notes.
7. **Safety margin m = 0.05** (appendix table) is a default I set for the threshold solver; confirm.
8. **Merge-strategy assessment column** ("measured in the repository") — the measured assessment descriptions (NMM net-loss example) come from your earlier pilot text; kept but verify they are your own observations, not published claims.
