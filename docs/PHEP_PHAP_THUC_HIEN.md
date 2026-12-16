# Phương pháp thực hiện — Mô hình tổng thể

> **LƯU Ý (tháng 11/2026):** Tài liệu này được viết trước khi thí nghiệm chính
> thức được chạy và giữ lại các ước lượng ban đầu (ví dụ ngân sách 20 FPS,
> DAT ~470 GFLOPs/khung @256, "36 tiles/ảnh", density network "~3 GFLOPs").
> Các con số chính thức của luận văn nằm trong `main.tex` Chương 3–4 (ngân
> sách thực tế 2 FPS, cost model 8.9 GFLOPs/MPx, E = 37,2 % trên validation
> / 49,9 % trên test-dev). Vui lòng xem `main.tex` là nguồn duy nhất.

**Đề tài:** Small Object Detection in UAV Imagery: A Controlled Evaluation and
Density-Adaptive Tiling (DAT)

**Tài liệu này mô tả chi tiết luồng hoạt động của hệ thống DAT** — từ khung
ảnh đầu vào đến danh sách box cuối cùng, bao gồm kiến trúc mạng, cách xây dựng
ground truth, chiến lược tile selection, và cơ chế merge. Đây là nội dung cho
Chương 4 (Methodology) của luận văn.

---

## Mục lục

1. [Tổng quan phương pháp DAT](#1-tổng-quan-phương-pháp-dat)
2. [Kiến trúc tổng thể](#2-kiến-trúc-tổng-thể)
3. [Density network: chi tiết triển khai](#3-density-network-chi-tiết-triển-khai)
4. [Xây dựng ground truth: Gaussian splatting](#4-xây-dựng-ground-truth-gaussian-splatting)
5. [Tile selection policy](#5-tile-selection-policy)
6. [Detector inference trên các ô đã chọn](#6-detector-inference-trên-các-ô-đã-chọn)
7. [Boundary-aware merging](#7-boundary-aware-merging)
8. [Huấn luyện: quy trình hai giai đoạn](#8-huấn-luyện-quy-trình-hai-giai-đoạn)
9. [Ablation study: ba backbone density](#9-ablation-study-ba-backbone-density)
10. [Tổng kết: so sánh với baseline](#10-tổng-kết-so-sánh-với-baseline)

---

<a name="1-tổng-quan-phương-pháp-dat"></a>
## 1. Tổng quan phương pháp DAT

### 1.1 Vấn đề

Tiled detection (SAHI) giải quyết bài toán vật thể nhỏ bằng cách phóng đại
input: cắt khung thành ô, chạy detector trên từng ô, merge kết quả. Tuy nhiên,
trên VisDrone val, **37.2 % ô 256 px rỗng** — tức là ~10 trong số 26 forward pass
mỗi khung bị lãng phí.

### 1.2 Ý tưởng chính

Thay vì chạy detector trên **tất cả** ô uniform grid, ta dùng một mạng density
nhẹ để dự đoán **nơi có vật thể**, rồi chỉ chạy detector trên các ô được chọn.
Mạng density học bài toán "có đồ ở đây không" — dễ hơn nhiều so với "đó là
cái gì, ở đâu chính xác" — nên có thể rẻ hơn ~100 lần detector.

### 1.3 Đóng góp

- **Mạng density mới:** thay thế "pass detector trên khung thu nhỏ" mà các
  phương pháp trước (ClusDet, dynamic tiling) dùng.
- **Chiến lược tile selection:** threshold + dilation + explore để cân bằng
  FP (lãng phí) và FN (mất vật vĩnh viễn).
- **Ablation:** so sánh CNN tự xây, ResNet-18, ViT-Tiny trên cả occupancy recall
  lẫn GFLOPs.
- **Đánh giá công bằng:** đo toàn bộ chi phí (kể cả pass density), báo đường
  cong recall–cost, dưới một giao thức cố định trước (`protocol.yaml`).

### 1.4 So sánh với SAHI baseline

| Thành phần | SAHI (baseline) | DAT (proposed) |
|---|---|---|
| Density estimate | Không có (uniform grid) | Mạng density (~3 GFLOPs) |
| Tile selection | Tất cả ô | Chỉ ô density ≥ threshold |
| Detector pass | ~26 pass @ 256 px | ~16–17 pass + density |
| Merge | Boundary-aware NMS | Giống SAHI |
| Training | Tiled training | Giống SAHI |

---

<a name="2-kiến-trúc-tổng-thể"></a>
## 2. Kiến trúc tổng thể

```
┌─────────────────────────────────────────────────────────────────┐
│ INPUT: khung ảnh UAV (ví dụ 1360×765)                           │
└───────────────────────┬─────────────────────────────────────────┘
                        │
        ┌───────────────▼───────────────────────┐
        │ BƯỚC 1: DENSITY NETWORK               │  ← ĐÓNG GÓP CHÍNH
        │ - Resize ảnh về input_size (512×512)  │
        │ - Dự đoán density map (gh×gw)         │
        │ - Output: 2 channels                  │
        │     • density: objects/cell           │
        │     • scale: mean object size (px)    │
        └───────────────┬───────────────────────┘
                        │
        ┌───────────────▼───────────────────────┐
        │ BƯỚC 2: TILE SELECTION POLICY         │
        │ - Threshold: max(abs_thresh, rel_thresh × map_max) │
        │ - Dilation: dilate_cells = 2          │
        │ - Optional: explore_stride_tiles      │
        │ → Danh sách (row, col) các ô cần chạy │
        └───────────────┬───────────────────────┘
                        │
        ┌───────────────▼───────────────────────┐
        │ BƯỚC 3: DETECTOR INFERENCE            │
        │ - Với mỗi ô được chọn:                │
        │   • Crop từ ảnh gốc                   │
        │   • Resize về imgsz (640)             │
        │   • Chạy YOLO / Faster R-CNN          │
        │   • Box chuyển về toạ độ ảnh gốc      │
        └───────────────┬───────────────────────┘
                        │
        ┌───────────────▼───────────────────────┐
        │ BƯỚC 4: BOUNDARY-AWARE MERGING        │
        │ - Ghép các mảnh qua mép ô             │
        │ - NMS thường trên union               │
        │ → Danh sách box cuối cùng             │
        └───────────────────────────────────────┘
```

### 2.1 Đầu vào và đầu ra

| Stage | Input | Output |
|---|---|---|
| Density network | Ảnh resize 512×512 | Density map 32×32 (2 channels) |
| Tile selection | Density map | List các ô (row, col) |
| Detector | Các ô crop | Box list (toạ độ ảnh gốc) |
| Merge | Box list | Box list cuối (toạ độ ảnh gốc) |

### 2.2 Tham số chính

| Tham số | Giá trị mặc định | Ý nghĩa |
|---|---|---|
| `input_size` | 512 | Kích thước input mạng density (vuông) |
| `stride` | 16 | `input_size / stride` = kích thước grid output |
| `cell_px` | 32 | Kích thước cell trong ảnh gốc |
| `sigma_cells` | 1.0 | Độ rộng Gaussian khi splat GT |
| `abs_thresh` | 0.5 | Ngưỡng tuyệt đối density |
| `rel_thresh` | 0.1 | Ngưỡng tương đối (so với map_max) |
| `dilate_cells` | 2 | Số cell giãn nở quanh vùng density cao |
| `explore_stride_tiles` | 64 | Quét thưa vùng chưa chọn (bảo hiểm) |

---

<a name="3-density-network-chi-tiết-triển-khai"></a>
## 3. Density network: chi tiết triển khai

### 3.1 Yêu cầu chức năng

Mạng density phải dự đoán **hai grid** tại `cell_px = 32`:

1. **Density:** mass tỷ lệ với số lượng vật thể mỗi cell.
2. **Scale:** kích thước trung bình vật thể (pixel) mỗi cell (0 = chưa biết).

Hai grid này được dùng bởi `uavdet.tiling.density.DensityMap` để:
- Chọn ô nào chạy detector.
- Chọn cỡ ô phù hợp cho từng vùng (vật nhỏ → ô nhỏ hơn).

### 3.2 Thiết kế input/output

**Input:** toàn bộ khung ảnh resize về `input_size × input_size` (512×512).
**Không preserve aspect ratio** — cả ảnh và target grid đều bị distortion
giống nhau; tại inference, map được resample lại về `(gh, gw)` thật của ảnh
→ distortion triệt tiêu. Letterboxing không cần thiết vì lãng phí compute
trên padding.

**Output:** grid cố định `input_size / stride` (32×32), sau đó resample về
grid thật của ảnh. Việc tách kích thước output khỏi tile grid cho phép một
model phục vụ mọi hình dạng ảnh trong dataset.

### 3.3 Backbones ablation

Ba backbone tăng dần chi phí, khớp với ablation trong luận văn:

| Backbone | Đặc điểm | Mục đích |
|---|---|---|
| **tiny** | CNN tự thiết kế, train từ đầu | Đề xuất chính — cheapest |
| **resnet18** | ImageNet pretrained, truncate stride 16 | So sánh với backbone phổ biến |
| **vit_tiny** | ImageNet pretrained ViT (cần `timm`) | Upper bound accuracy |

Mục tiêu ablation **không phải** tìm backbone chính xác nhất, mà là xác định
nơi accuracy ngừng cải thiện — vì density estimate đắt như detector nó thay
thế sẽ phá vỡ mục đích phương pháp.

### 3.4 Kiến trúc chi tiết (tiny CNN)

```
Input (3 channels, 512×512)
  ↓
Conv 3×3, 64 filters, stride 2 → 256×256
Conv 3×3, 64 filters, stride 1 → 256×256
MaxPool 3×3, stride 2 → 128×128
  ↓
Conv 3×3, 128 filters, stride 2 → 64×64
Conv 3×3, 128 filters, stride 1 → 64×64
MaxPool 3×3, stride 2 → 32×32
  ↓
Conv 3×3, 256 filters, stride 2 → 16×16
Conv 3×3, 256 filters, stride 1 → 16×16
MaxPool 3×3, stride 2 → 8×8
  ↓
ConvTranspose 3×3, 128 filters, stride 2 → 16×16
Conv 3×3, 128 filters, stride 1 → 16×16
  ↓
ConvTranspose 3×3, 64 filters, stride 2 → 32×32
Conv 3×3, 64 filters, stride 1 → 32×32
  ↓
Conv 1×1, 2 filters (density + scale) → 32×32×2
```

**Số lượng tham số:** ~1.5M (so với ~11M của YOLOv8s).
**Chi phí:** ~2–3 GFLOPs (so với ~28.6 GFLOPs của YOLOv8s @ 640).

### 3.5 Output heads

Hai channel đầu ra:

- **Channel 0 (density):** giá trị dương, biểu thị số vật/cell. Không cần
  activation sigmoid — MSE loss trực tiếp trên giá trị thực.
- **Channel 1 (scale):** giá trị dương, chia cho `scale_norm = 64` trước khi
  regression (để target nằm trong khoảng 0–1).

---

<a name="4-xây-dựng-ground-truth-gaussian-splatting"></a>
## 4. Xây dựng ground truth: Gaussian splatting

### 4.1 Quy trình

Với mỗi ảnh huấn luyện:

1. **Chọn cell size:** `cell_px = 32`. Ảnh 1360×765 → grid `43×24`.
2. **Khởi tạo:** grid zeros.
3. **Splat tâm box:** với mỗi GT box:
   - Tìm tâm `(cx, cy)` trong toạ độ ảnh.
   - Đổi sang toạ độ grid: `gx = cx / cell_px`, `gy = cy / cell_px`.
   - Cộng 1.0 vào cell chứa tâm (hoặc splat Gaussian).
4. **Làm mờ:** áp dụng Gaussian filter với `sigma_cells = 1.0`.

### 4.2 Tại sao làm mờ?

- **Học hàm trơn:** nếu target là các đỉnh nhọn cô lập, mạng không học được
  hàm liên tục của vị trí.
- **Lỗi mềm:** dự đoán lệch 1 cell chỉ sai nhẹ, không sai hoàn toàn.
- **Bảo toàn tổng:** blur bảo toàn sum → grid vẫn tổng đúng số vật.

### 4.3 Implementation

```python
def _gaussian_splat(grid: int, xs: np.ndarray, ys: np.ndarray,
                    weights: np.ndarray, sigma: float) -> np.ndarray:
    """Splat points onto grid, preserving total weight."""
    out = np.zeros((grid, grid), dtype=np.float32)
    if len(xs) == 0:
        return out

    if sigma <= 0:  # degenerate: plain histogram
        gx = np.clip(xs.astype(int), 0, grid - 1)
        gy = np.clip(ys.astype(int), 0, grid - 1)
        np.add.at(out, (gy, gx), weights)
        return out

    rad = max(1, int(np.ceil(3 * sigma)))
    ax = np.arange(-rad, rad + 1)
    for x, y, w in zip(xs, ys, weights):
        ix, iy = int(np.floor(x)), int(np.floor(y))
        gx = np.exp(-((ax + ix - x + 0.5) ** 2) / (2 * sigma ** 2))
        gy = np.exp(-((ax + iy - y + 0.5) ** 2) / (2 * sigma ** 2))
        patch = np.outer(gy, gx)
        s = patch.sum()
        if s <= 0:
            continue
        patch *= w / s
        # Clamp patch to grid bounds and add
        ...
    
    # Renormalise to preserve total mass
    out /= out.sum() / weights.sum()
    return out
```

### 4.4 Scale channel

Với mỗi GT box, tính kích thước `sqrt(w × h)` và splat vào channel scale
cùng vị trí như density. Tại inference, scale dự đoán được dùng để chọn cỡ
ô: vùng có vật nhỏ → ô nhỏ hơn (256 px); vùng có vật lớn → ô lớn hơn (384–512
px).

---

<a name="5-tile-selection-policy"></a>
## 5. Tile selection policy

### 5.1 Thresholding

Sau khi dự đoán density map, chọn ô nếu:

```
density_cell ≥ max(abs_thresh, rel_thresh × map_max)
```

Trong đó:
- `abs_thresh = 0.5`: ngưỡng tuyệt đối.
- `rel_thresh = 0.1`: ngưỡng tương đối (10% của giá trị max trong map).

Kết hợp hai ngưỡng để tránh:
- **Over-select:** chọn quá nhiều ô nếu map_max rất cao.
- **Under-select:** bỏ sót vùng có vật nếu map_max thấp.

### 5.2 Dilation

Sau threshold, **giãn nở** vùng được chọn bằng `dilate_cells = 2`:

```
dilated_mask = binary_dilation(selected_mask, structure=3×3, iterations=2)
```

Lý do:
- **Biên an toàn:** đảm bảo vật gần biên ô vẫn nằm trong ô được chọn.
- **Che phủ cụm:** nếu mật độ ước lượng lệch 1–2 cell, dilation bù lại.

### 5.3 Explore strategy (optional)

Để tránh bỏ sót cả một cụm mà density network không phát hiện, thêm bước
quét thưa:

```
explore_stride_tiles = 64  # pixel
```

Quét các vị trí thưa trên vùng chưa được chọn, nếu phát hiện vật (qua detector
nhanh hoặc heuristic) thì thêm vào danh sách. Đây là **bảo hiểm** — chi phí
thấp vì chỉ quét thưa, không phải toàn bộ vùng trống.

### 5.4 Tính bất đối xứng của sai số

| Loại sai | Chi phí |
|---|---|
| **FP** (chạy ô rỗng) | Lãng phí 1 pass — mất một phần tiết kiệm. |
| **FN** (bỏ ô có vật) | **Vật mất vĩnh viễn — không giai đoạn sau cứu được.** |

→ Chính sách nghiêng về **over-select**: threshold thấp, dilation rộng,
explore thưa. Báo cáo **đường cong recall–cost** thay vì một điểm.

### 5.5 Coverage ceiling

```
coverage = fraction_of_GT_with_center_in_selected_tiles
```

Đây là **trần recall cứng** của DAT: nếu coverage = 0.85 thì recall tối đa
có thể đạt là 0.85 (không thể vượt qua). Luôn báo cáo coverage cùng với
recall thực tế.

---

<a name="6-detector-inference-trên-các-ô-đã-chọn"></a>
## 6. Detector inference trên các ô đã chọn

### 6.1 Quy trình

Với mỗi ô được chọn:

1. **Crop:** lấy vùng ảnh tương ứng (toạ độ ảnh gốc).
2. **Resize:** về `imgsz = 640` (hoặc 512 tùy cấu hình).
3. **Inference:** chạy detector (YOLOv8s, Faster R-CNN, RT-DETR).
4. **Transform box:** đổi toạ độ box từ toạ độ ô cục bộ về toạ độ ảnh gốc.

### 6.2 Detector architectures

Ba kiến trúc reference point:

| Họ | Architecture | Vai trò |
|---|---|---|
| One-stage | YOLOv8s | **Detector chính** (default) |
| Two-stage | Faster R-CNN (ResNet-50) | Reference point |
| Query-based | RT-DETR | Reference point (nếu lịch trình cho phép) |

### 6.3 Tiled training

Detector được **huấn luyện trên ô**, không phải khung nguyên:

- Clip GT box theo biên ô.
- Lọc sliver: bỏ box ≤ 2 px cạnh sau clip.
- Giữ một phần ô rỗng (`empty_keep_prob = 0.1`).

Lợi ích: detector thấy vật ở tỷ lệ mà ô trình bày (57 px @ 256 px tile) —
khác biệt so với detector train trên khung 1360 px (10.7 px).

### 6.4 Max detections

Nâng `max_det` để tránh trần recall im lặng:

- Whole-frame: ≥ 1000.
- Per-tile: 300 (ổn vì mỗi ô ít vật).
- Merged total: 2000 (`MergeConfig.max_detections`).

---

<a name="7-boundary-aware-merging"></a>
## 7. Boundary-aware merging

### 7.1 Vấn đề

Khi tiling, một vật bị cắt bởi mép ô → ô 1 báo nửa trái, ô 2 báo nửa phải.
Hai nửa box có **IoU ≈ 0** → NMS thường giữ cả hai → mất vật + nhận 2 FP.

### 7.2 Giải pháp: boundary-aware NMS

1. **Đánh dấu cạnh:** mỗi box có flag cho biết cạnh nào nằm trên **mép ô
   nội bộ** (không tính mép ảnh).
2. **Ghép mảnh:** tìm các cặp box có cạnh đối diện qua cùng một đường nối
   (seam), hợp nhất thành union.
3. **NMS thường:** chạy NMS trên danh sách đã ghép.

### 7.3 Implementation

```python
def boundary_aware_merge(tile_boxes: List[Tensor], 
                         tile_positions: List[Tuple[int, int]],
                         tile_size: int) -> Tensor:
    """
    tile_boxes: box list trong toạ độ ô cục bộ
    tile_positions: (row, col) của mỗi ô
    Trả về: box list trong toạ độ ảnh gốc, đã merge
    """
    # 1. Transform to global coords
    global_boxes = []
    for boxes, (row, col) in zip(tile_boxes, tile_positions):
        global_x = boxes + (col * tile_size, row * tile_size)
        # Flag edges on interior seams
        flags = mark_interior_edges(global_x, row, col, tile_size)
        global_boxes.append((global_x, flags))
    
    # 2. Stitch fragments across seams
    stitched = stitch_opposite_fragments(global_boxes)
    
    # 3. Standard NMS
    merged = nms(stitched, iou_threshold=0.5)
    
    return merged
```

### 7.4 So sánh chiến lược

| Chiến lược | Kết quả đo |
|---|---|
| `nms` | Giữ cả hai nửa box — strawman |
| `nmm` | Bắt mảnh vỡ nhưng TP nhỏ bị hút vào FP lớn — **mất ròng** |
| **`boundary_aware`** | **Mặc định** — tốt nhất |

---

<a name="8-huấn-luyện-quy-trình-hai-giai-đoạn"></a>
## 8. Huấn luyện: quy trình hai giai đoạn

### 8.1 Giai đoạn 1: Huấn luyện detector trên ô

1. **Chuẩn bị dữ liệu:**
   - Chia ảnh train thành ô 256 px, overlap 20%.
   - Chuyển GT box sang toạ độ ô, lọc sliver.
   - Ghi nhãn YOLO format (cxcywh chuẩn hoá).
2. **Huấn luyện:**
   - Model: YOLOv8s.
   - Epochs: 50–100 (theo `protocol.yaml`).
   - Batch: 16 (Colab T4).
   - Optimizer: SGD/AdamW (theo protocol).
3. **Đánh giá:**
   - Uniform tiling baseline trên val.
   - AP, AP50, AP75, size-stratified AP.

### 8.2 Giai đoạn 2: Huấn luyện density network

1. **Chuẩn bị GT:**
   - Với mỗi ảnh train, xây density map (Gaussian splatting).
   - Scale map: splat kích thước vật.
2. **Huấn luyện:**
   - Loss: MSE (density + scale).
   - Weight: nhân trọng số trên cell khác 0.
   - Epochs: 50–100.
3. **Đánh giá:**
   - Occupancy recall trên val.
   - GFLOPs, tiles/image.
   - Đường cong recall–cost.

### 8.3 Quy trình đánh giá DAT

1. Load detector checkpoint.
2. Load density network checkpoint.
3. Với mỗi ảnh val:
   - Chạy density network → density map.
   - Apply tile selection policy → danh sách ô.
   - Chạy detector trên các ô.
   - Merge → box list.
4. Tính metrics: AP, recall@FPPI, GFLOPs, tiles/image.
5. Vẽ đường cong recall–cost.

---

<a name="9-ablation-study-ba-backbone-density"></a>
## 9. Ablation study: ba backbone density

### 9.1 Mục tiêu

Xác định backbone nào đạt **≥ 90 % occupancy recall** với **≤ 1/10 chi phí
pass bị thay thế** (≤ 2.9 GFLOPs nếu pass thô là YOLOv8s @ 640).

### 9.2 Cấu hình

| Backbone | Params | GFLOPs | Occupancy recall (hy vọng) |
|---|---|---|---|
| tiny (CNN) | ~1.5M | ~2–3 | ≥ 90 % |
| resnet18 | ~11M | ~10–15 | ≥ 90 % |
| vit_tiny | ~5M | ~5–8 | ≥ 90 % |

### 9.3 Kết quả mong đợi

- **tiny CNN:** đạt mục tiêu — chọn làm default.
- **resnet18/vit_tiny:** accuracy cao hơn nhưng chi phí cao — dùng để chứng
  minh diminishing returns.
- **Detector pass baseline:** ~28.6 GFLOPs (YOLOv8s @ 640) — quá đắt.

### 9.4 Tiêu chí thành công

| Tiêu chí | Mục tiêu | Kết quả |
|---|---|---|
| Occupancy recall | ≥ 90 % | ? |
| GFLOPs | ≤ 2.9 | ? |
| Coverage ceiling | ≥ 0.85 | ? |

---

<a name="10-tổng-kết-so-sánh-với-baseline"></a>
## 10. Tổng kết: so sánh với baseline

### 10.1 So sánh chi phí

| Phương pháp | Pass/khung | GFLOPs/khung | Tiết kiệm |
|---|---|---|---|
| Uniform 256 px | ~26 | ~744 | baseline |
| DAT (tiny CNN) | ~16–17 + density | ~470 | **37 %** ✓ |
| DAT (ResNet-18) | ~16–17 + density | ~500 | 33 % |
| ClusDet-style | 1 coarse + selective | ~496 | 33 % |

### 10.2 So sánh accuracy

| Phương pháp | AP (val) | Recall@1.0 FPPI |
|---|---|---|
| Uniform 256 px | ? | ? |
| DAT (tiny CNN) | chênh ≤ 1.0 AP | tương đương |
| DAT (ResNet-18) | chênh ≤ 1.0 AP | tương đương |

### 10.3 Thành công theo tiêu chí luận văn

| Mục tiêu | Tiêu chí | Kết quả | Phán quyết |
|---|---|---|---|
| Density network | ≥ 90 % recall, ≤ 2.9 GFLOPs | ? | ? |
| DAT | ≥ 2/3 empty-tile fraction realised, recall chênh ≤ 1.0 AP | ? | ? |
| Baseline | Tái tạo trong ±1.0 AP | ? | ? |

Nếu DAT đạt **tiết kiệm ≥ 24.8 %** (2/3 × 37.2 %) với recall chênh ≤ 1.0 AP
→ **thành công**. Nếu 18.6–24.8 % → **một phần**. Dưới 18.6 % → **tuyên bố
thất bại**, báo cáo như vậy (luận văn đã cam kết).

---

## Phụ lục: pseudocode tổng thể

```python
def dat_inference(image: Image, detector: Detector, 
                  density_net: DensityNet, config: DATConfig):
    """
    Density-Adaptive Tiling inference pipeline.
    """
    # Bước 1: Density prediction
    density_input = resize(image, (config.input_size, config.input_size))
    density_map, scale_map = density_net(density_input)
    
    # Bước 2: Tile selection
    selected_cells = threshold_and_dilate(
        density_map,
        abs_thresh=config.abs_thresh,
        rel_thresh=config.rel_thresh,
        dilate_cells=config.dilate_cells
    )
    
    # Optional: explore sparse regions
    if config.explore_stride_tiles > 0:
        explored_cells = explore_sparse(
            density_map,
            selected_cells,
            stride=config.explore_stride_tiles
        )
        selected_cells = union(selected_cells, explored_cells)
    
    # Bước 3: Detector inference on selected tiles
    all_boxes = []
    for (row, col) in selected_cells:
        tile = crop_tile(image, row, col, config.tile_size)
        tile_input = resize(tile, (config.imgsz, config.imgsz))
        boxes = detector.predict(tile_input)
        boxes_global = transform_to_global(boxes, row, col, config.tile_size)
        all_boxes.append(boxes_global)
    
    # Bước 4: Boundary-aware merging
    merged_boxes = boundary_aware_nms(all_boxes, config.tile_size)
    
    return merged_boxes
```
