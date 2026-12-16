# Lý thuyết cơ sở — Sắp xếp theo luồng hoạt động của mô hình (DAT)

> **LƯU Ý (tháng 11/2026):** Tài liệu này được viết trước khi thí nghiệm chính
> thức được chạy và giữ lại các ước lượng ban đầu (ví dụ ngân sách 20 FPS,
> DAT ~470 GFLOPs/khung @256, "36 tiles/ảnh", density network "~3 GFLOPs").
> Các con số chính thức của luận văn nằm trong `main.tex` Chương 3–4 (ngân
> sách thực tế 2 FPS, cost model 8.9 GFLOPs/MPx, E = 37,2 % trên validation
> / 49,9 % trên test-dev). Vui lòng xem `main.tex` là nguồn duy nhất.

**Đề tài:** Small Object Detection in UAV Imagery: A Controlled Evaluation and
Density-Adaptive Tiling (DAT)

**Tài liệu này sắp xếp toàn bộ lý thuyết theo đúng thứ tự dữ liệu di chuyển
qua hệ thống** — từ khung ảnh UAV tới danh sách box cuối cùng. Mỗi mục trả lời
câu hỏi "tại sao giai đoạn này tồn tại" và "lý thuyết nào quyết định cách nó
hoạt động".

```
LUỒNG HOẠT ĐỘNG CỦA HỆ THỐNG DAT

┌─────────────────────────────────────────────────────────────────────┐
│ BƯỚC 0  KHUNG ẢNH UAV                                              │
│         vật thể nhỏ, phân bố không đều                              │
│         (Mục 1: đặc tính miền bài toán)                             │
└───────────────┬─────────────────────────────────────────────────────┘
                │
        ┌───────▼──────────────────────────┐
        │ BƯỚC 1  DENSITY NETWORK          │  ← ĐÓNG GÓP CỦA LUẬN VĂN
        │ dự đoán map mật độ (rẻ, 1 lần)   │
        │ (Mục 5)                          │
        └───────┬──────────────────────────┘
                │ threshold + dilation
        ┌───────▼──────────────────────────┐
        │ BƯỚC 2  TILE SELECTION            │
        │ chỉ chọn ô có vật thể             │
        │ (Mục 6)                          │
        └───────┬──────────────────────────┘
                │
        ┌───────▼──────────────────────────┐
        │ BƯỚC 3  DETECTOR TRÊN TỪNG Ô      │
        │ YOLO / Faster R-CNN / RT-DETR     │
        │ (Mục 3, 4)                       │
        └───────┬──────────────────────────┘
                │ box từng ô, toạ độ ô cục bộ
        ┌───────▼──────────────────────────┐
        │ BƯỚC 4  MERGE VỀ TOẠ ĐỘ ẢNH      │
        │ boundary-aware NMS               │
        │ (Mục 7)                          │
        └───────┬──────────────────────────┘
                │
        ┌───────▼──────────────────────────┐
        │ BƯỚC 5  ĐÁNH GIÁ                  │
        │ AP theo bin, recall@FPPI, TIDE    │
        │ (Mục 9)                          │
        └───────────────────────────────────┘

Song song: HUẤN LUYỆN (Mục 4: tiled training, label assignment)
           CHI PHÍ (Mục 8: GFLOPs, ngân sách 20 FPS)
           DỮ LIỆU (Mục 2: VisDrone)
```

---

## Mục lục

- [Mục 1 — Đặc tính miền bài toán: ảnh UAV](#mục-1)
- [Mục 2 — Dữ liệu VisDrone: nguồn cấp cho toàn luồng](#mục-2)
- [Mục 3 — Kiến trúc detector: thứ chạy ở Bước 3](#mục-3)
- [Mục 4 — Huấn luyện detector trên ô: yếu tố quyết định chất lượng Bước 3](#mục-4)
- [Mục 5 — Density network: quyết định chi tiêu ở đâu](#mục-5)
- [Mục 6 — Tiling & Tile Selection](#mục-6)
- [Mục 7 — Merging: tái hợp kết quả các ô](#mục-7)
- [Mục 8 — Kế toán chi phí: GFLOPs và ngân sách](#mục-8)
- [Mục 9 — Đánh giá: đo luồng đầu-cuối](#mục-9)
- [Mục 10 — Triển khai trên thiết bị biên](#mục-10)
- [Mục 11 — Tổng hợp: mỗi giai đoạn dùng lý thuyết nào](#mục-11)

---

<a name="mục-1"></a>
## Mục 1 — Đặc tính miền bài toán: ảnh UAV

*Mọi thiết kế phía sau đều suy ra từ bốn đặc tính này.*

### 1.1 Vật thể cực nhỏ

| Đại lượng | Giá trị đo trên VisDrone |
|---|---|
| Vật median (val) | 22.8 px (`sqrt(w×h)`) |
| Vật p10 (val) | 9.5 px |
| Vật p90 (val) | 58.4 px |
| Vật dưới 16 px (val) | 30.8 % |
| Vật median (AI-TOD-v2, để đối chiếu) | 12.7 px |

Với camera 1080p, góc rộng, bay cao 100 m: một người đi bộ chiếm ~15 px.
Ở kích thước đó vật **không còn texture, không hình dạng, không ngữ cảnh**
— đây là sàn cứng vật lý của bài toán.

### 1.2 Số học mất thông tin khi resize

Mạng nhận input cố định (`imgsz` = 640). Ảnh val điển hình 1360 × 765:

```
scale = 640/1360 = 0.47
vật median 22.8 px → 10.7 px tại input mạng
tại P3 (stride 8): 10.7/8 = 1.3 cell
```

**Vật median chiếm 1.3 cell ở mức detect mịn nhất của mạng.** Con số này
biện minh cho tiling (Mục 6) — và vì detector được thiết kế cho COCO (vật
lớn gấp nhiều lần), ta không sửa mạng mà **làm bài toán trông giống bài toán
mạng giỏi**.

### 1.3 Phân bố vật thể không đều

| Số vật / ảnh | Train | Val |
|---|---|---|
| mean | 53.0 | 70.7 |
| median | 42 | 65 |
| **max** | **902** | **317** |

Vật thể tụ thành cụm (giao lộ, đám đông); phần lớn khung hình là trời/đường
trống. Đo được trên val (overlap 20 %): **37.2 % ô 256 px rỗng, 6.6 % ô
512 px rỗng**. Bảng đầy đủ ở Mục 6.4. Tính không đều này là *điều kiện tồn
tại* của DAT: nếu vật trải đều thì không có gì để chọn.

### 1.4 Ràng buộc phần cứng bay

Bay bằng pin. Độ chính xác, thời gian bay, diện tích phủ cùng rút từ **một
ngân sách compute on-board**. Chi phí convolution theo **bình phương cạnh
input** (640 → 1×, 1280 → 4×) nên không thể cứ nâng resolution. Ngân sách
cố định của luận văn: **≥ 20 FPS trên Jetson Orin Nano tại FP16** (≤ 50
ms/khung). Chi tiết ở Mục 8.

---

<a name="mục-2"></a>
## Mục 2 — Dữ liệu VisDrone: nguồn cấp cho toàn luồng

*Dữ liệu喂养 nuôi cả ba giai đoạn học: huấn luyện detector, xây ground truth
density, đánh giá. Lỗi ở đây lọt vào mọi số liệu phía sau.*

### 2.1 Splits

| Split | Ảnh | Vai trò |
|---|---|---|
| train | 6,471 | huấn luyện |
| **val** | **548** | **split đánh giá chính thức** (cố định trong `protocol.yaml`) |
| test-dev | 1,610 | nhãn **công bố** — dùng làm held-out khi tinh chỉnh |
| test-challenge | — | nhãn giữ riêng, chỉ mở trong challenge |

### 2.2 Định dạng annotation

Một `.txt` mỗi ảnh, mỗi dòng 8 trường:

```
bbox_left, bbox_top, bbox_width, bbox_height, score, category, truncation, occlusion
```

- Toạ độ `xywh`, đơn vị pixel.
- `score`: **0 = vùng IGNORE, 1 = được đánh giá** — không phải confidence!
- `category`: 0–11; 10 lớp đánh giá là id 1–10 (id 0 = ignored regions,
  id 11 = others — hai id này không phải lớp).
- File có thể UTF-8 BOM, dấu phẩy cuối dòng → parser phải dùng
  `encoding="utf-8-sig"` và strip dấu phẩy.

Chuyển sang YOLO: `class = visdrone_category − 1`, toạ độ chuẩn hoá
`cxcywh / img_size`. **Quên `−1` → mọi class lệch 1 → AP gần 0 vì lý do
không liên quan phương pháp.**

### 2.3 Phân bố 10 lớp (class imbalance)

| id | Lớp | Train | Val |
|---|---|---|---|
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

mAP lấy trung bình **đồng đều giữa các class** → AP của bus (251 instance)
rất nhiễu giữa các lần chạy. Luôn báo instance count cạnh AP từng class.

### 2.4 Ignored regions — xử lý sai là mọi số liệu sai

Val có **1,410** vùng ignore; train có **10,345**. Đây là vùng annotator
không dán nhãn (đám đông xa, phản chiếu...) — chứa vật **không có trong
ground truth**.

| Cách xử lý | Hậu quả |
|---|---|
| **Đúng:** ghi `iscrowd=1` trong COCO | Detection rơi vào bị loại khỏi PR curve (không TP không FP) |
| Sai: xoá box ignore | Vật thật bên trong thành FP → precision và AP giảm vô cớ |
| Sai: coi là class 0/11 | Hỏng class mapping, train 11–12 lớp |

Khi **huấn luyện**: không dùng làm positive; lý tưởng loại trừ loss bên trong
chúng để không phạt mô hình detect vật thật ở đó. Ghi rõ quy ước vào báo cáo
— các paper khác nhau về điểm này (một phần của protocol drift mà luận văn
ghi nhận).

### 2.5 Giới hạn `max_det` (trần recall im lặng)

| Framework | Mặc định | Tác động lên val |
|---|---|---|
| torchvision (`box_detections_per_img`) | **100** | **~11 % vật thể val không thể phát hiện** |
| Ultralytics (`max_det`) | 300 | 0.09 % ngoài tầm |

Quy tắc: whole-frame → nâng ≥ 1000; per-tile 300 ổn nhưng **tổng merge không
được cap** (mặc định `MergeConfig.max_detections = 2000`); evaluation dùng
`max_dets = 1500` (quy ước AR_1500 của AI-TOD).

### 2.6 Các benchmark khác (ngữ cảnh, không đánh giá)

AI-TOD-v2 (tiny regime, 12.7 px mean — dành cho giai đoạn sau), SODA (aerial +
driving), DOTA (oriented box, remote sensing). Luận văn chỉ đánh giá trên
VisDrone; số công bố của các benchmark này là **ngữ cảnh, không phải
baseline** (khoảng cách 4.6 điểm giữa số Dome-DETR gốc và bản tái lập của
D³R-DETR chứng minh vì sao).

---

<a name="mục-3"></a>
## Mục 3 — Kiến trúc detector: thứ chạy ở Bước 3

### 3.1 Detection là gì

Mỗi kết quả gồm 3 phần: **bounding box** + **class** + **confidence**.
Detector phát ra hàng nghìn box thô; score threshold + NMS (Mục 7) cắt về
danh sách cuối.

| Định dạng box | Nghĩa | Ai dùng |
|---|---|---|
| `xyxy` | góc trên-trái, góc dưới-phải | torchvision, `uavdet` |
| `xywh` | góc trên-trái + rộng + cao | COCO, VisDrone |
| `cxcywh` chuẩn hoá | tâm + kích thước / ảnh | YOLO |

### 3.2 Ba họ kiến trúc (ba reference point của luận văn)

| Họ | Đại diện | Cơ chế | Vai trò trong luận văn |
|---|---|---|---|
| Two-stage | Faster R-CNN | RPN đề xuất vùng → head phân loại | reference point |
| One-stage | YOLO | một forward pass ra box + class trực tiếp | **detector chính** |
| Query-based | DETR, RT-DETR | tập query + attention transformer | reference point nếu lịch trình cho phép |

Tất cả được thiết kế cho phân bố COCO — ngay cả vật "small" của COCO cũng lớn
gấp nhiều lần vật UAV. Đó là lý do DAT không sửa detector mà sửa *cách feed
input vào detector*.

### 3.3 Backbone, stride, Feature Pyramid

Backbone trích xuất đặc trưng, giảm dần độ phân giải. **Stride** = hệ số
downsample tích luỹ (stride 8 → một cell output phủ vùng 8×8 input). FPN giữ
nhiều độ sâu và detect ở tất cả:

| Mức | Stride | Grid @ 640 | Cells | Vật nhỏ nhất biểu diễn được |
|---|---|---|---|---|
| P2 | 4 | 160×160 | 25,600 | ~8 px |
| **P3** | **8** | **80×80** | **6,400** | **~16 px** |
| P4 | 16 | 40×40 | 1,600 | ~32 px |
| P5 | 32 | 20×20 | 400 | ~64 px |

**YOLOv8 detect ở P3–P5: 8,400 cell @ 640. Thêm P2 → 34,000 cell (gấp 4).**
Vì P2 đắt mà vật 10–20 px cần nó, gần như paper nào trong lĩnh vực cũng thêm
P2 hoặc tranh luận về nó — và đây là một trong ba nhánh làm **tăng** chi phí,
điều DAT đi ngược.

### 3.4 Anchor / anchor-free

**Anchor** = box tham chiếu đặt tại mọi cell; mạng dự đoán offset. YOLOv8
**anchor-free** — dự đoán cạnh box trực tiếp từ cell. Lưu ý protocol: **không
hiệu chỉnh anchor cho riêng một phía so sánh** — nếu hiệu chỉnh thì hiệu
chính mọi phía và ghi vào giao thức.

### 3.5 Kinh phí chọn YOLOv8s

~28.6 GFLOPs @ 640, điểm cân bằng accuracy/cost cho một dự án sinh viên.
Quy mô: n < s < m < l < x.

---

<a name="mục-4"></a>
## Mục 4 — Huấn luyện detector trên ô: yếu tố quyết định chất lượng Bước 3

*Lý thuyết ở đây quyết định detector thấy gì trong lúc học, do đó quyết định
mọi con số AP phía sau.*

### 4.1 Tiled training, không chỉ tiled inference

Số liệu từ paper SAHI:

| Cách làm | Lợi ích AP |
|---|---|
| Chỉ chia ô lúc inference | +5.1 – 6.8 |
| Chia ô inference **+ fine-tune trên ô** | **+12.7 – 14.5** |

Detector train trên khung 1360 px chưa từng thấy vật ở tỷ lệ một ô 256 px
trình bày (57 px). Nên **train trên ô** — default trong repo, không phải
tuỳ chọn.

### 4.2 Sinh ô huấn luyện

- Clip box theo biên ô; **lọc sliver**: bỏ box còn ≤ 2 px cạnh sau khi clip;
  cân nhắc bỏ box mất > 50 % diện tích — nếu không, dạy mô hình rằng dải
  2 px là ô tô.
- **Giữ một phần ô rỗng** (`empty_keep_prob = 0.1`): bỏ hết ô trống → mô
  hình không học được "không có gì" → FP bùng nổ lúc inference; giữ hết →
  lãng phí epoch vào bầu trời. Là lựa chọn protocol — ghi lại cái đang dùng.
- Ở 256 px: ~36 ô/ảnh train, 51.1 % ô rỗng.

### 4.3 Label assignment — vì sao vật nhỏ bị gán nhãn kém

Trong training, mỗi prediction cell cần được gán là positive cho một GT.
Tiêu chí IoU với vật nhỏ rất sớm rơi dưới ngưỡng → **vật nhỏ không được gán
positive → loss hầu như không thấy khi nó bị miss**.

**IoU khắc nghiệt vì nó là tỷ số:**

| GT | Lệch 2 trục | IoU | Đạt ≥ 0.5? |
|---|---|---|---|
| 15 px | 3 px | 0.47 | không |
| 100 px | 20 px | 0.47 | không |

Nhánh nghiên cứu thay thế IoU *trong lúc train*:

- **NWD** (AI-TOD-v2): mô hình hoá box thành Gaussian, đo khoảng cách
  Wasserstein — không đổi nhanh theo kích thước box.
- **RFLA**: gán theo trường receptive field Gaussian.
- **SimD**: similarity distance.

Ngoài phạm vi triển khai, nhưng cần hiểu **tại sao chúng tồn tại** để viết
Related Work và trả lời hội đồng.

### 4.4 Kết luận của mục này cho pipeline

Thiết kế huấn luyện (tile size, empty ratio, filter sliver, không tinh chỉnh
anchor riêng phương pháp nào) là **biến protocol** — chúng phải cố định trong
`protocol.yaml` trước lần chạy thật, nếu không mọi so sánh sau này đo khác
biệt cấu hình chứ không đo phương pháp.

---

<a name="mục-5"></a>
## Mục 5 — Density network: quyết định chi tiêu ở đâu (Bước 1)

*Đóng góp chính của luận văn. Thay thế "pass detector trên khung thu nhỏ"
mà các phương pháp density-guided trước đây (ClusDet, dynamic tiling) dùng.*

### 5.1 Ý tưởng, mượn từ crowd counting

Crowd counting không detect từng người — nó dự đoán **density map**: grid
mỗi cell chứa khối lượng vật. Mượn công thức, đổi ứng dụng: **tile selection**
thay vì đếm.

### 5.2 Vì sao "where" rẻ hơn "what" ~100 lần

| | Detector | Density network |
|---|---|---|
| Output mỗi cell | 4 toạ độ + 10 class score × anchors | **1 con số** |
| Grid @ 640 | 8,400 cell | ~1,032 cell (43×24) |
| Cần phân giải cao? | có (là vấn đề) | **không** — vệt sáng là vệt sáng |
| Cần backbone sâu? | có, cho ngữ nghĩa | **không** — "có đồ không" là câu hỏi texture cấp thấp |
| Cần NMS? | có | không |
| Sai số chấp nhận | 2 px | **1 cell 32 px** |

→ Bài toán dễ hơn ~1,000 lần → dùng mạng nhỏ hơn ~100 lần. **Đây là cơ sở
lý luận cho toàn bộ method**: quyết định phải rẻ hơn phần việc nó tiết kiệm.

### 5.3 Xây ground truth: Gaussian splatting

Mỗi ảnh train:

1. Cỡ cell 32 px (`grid_cell_px`). Ảnh 1360×765 → grid 43×24.
2. Với mỗi GT box: cộng 1.0 vào cell chứa **tâm** box.
3. Làm mờ grid bằng Gaussian (`smooth_sigma_cells = 1.6`).

Ba lý do làm mờ: (a) mục tiêu là đỉnh nhọn cô lập thì không học được hàm
trơn; (b) dự đoán lệch 1 cell chỉ sai nhẹ; (c) blur **bảo toàn tổng** — grid
vẫn tổng đúng số vật.

### 5.4 Loss và huấn luyện

**MSE** giữa grid dự đoán và mục tiêu — hồi quy thuần. Hai lưu ý sống còn:

- Mục tiêu gần như toàn 0 → **nhân trọng số cell khác 0**, nếu không mạng
  học in ra toàn 0 (MSE vốn đã thấp).
- Theo dõi **recall của ô có vật** (occupancy recall), không phải MSE — hai
  metric có thể di chuyển ngược chiều.

### 5.5 Từ map sang quyết định: ngưỡng + dilation + explore

```
chọn ô nếu: density_cell ≥ max(abs_thresh, rel_thresh × map_max)
sau đó giãn nở: dilate_cells = 2 (biên an toàn)
tùy chọn: explore_stride_tiles — quét thưa vùng chưa chọn (bảo hiểm chống bỏ sót cả cụm)
```

**Tính bất đối xứng của hai loại sai:**

| Sai | Chi phí |
|---|---|
| FP (chạy ô rỗng) | lãng phí 1 pass — mất một phần tiết kiệm |
| FN (bỏ ô có vật) | **vật mất vĩnh viễn — không giai đoạn sau cứu được** |

→ nghiêng over-select; **báo đường cong recall–cost, không báo một điểm**;
ngưỡng chỉ dịch chuyển trên đường cong.

### 5.6 Ablation đã cam kết

CNN tự xây < ResNet-18 pretrained < ViT-Tiny pretrained, so với **pass detector
bị thay thế**, trên cả occupancy recall lẫn GFLOPs. Tiêu chí (Mục 9.5): ≥ 90 %
occupied-tile recall với ≤ 1/10 chi phí (≤ 2.9 GFLOPs nếu pass thô là
YOLOv8s @ 640).

### 5.7 Coverage ceiling

`region_coverage()` = tỉ lệ GT có tâm nằm trong ô được chọn = **trần recall
cứng của DAT**. Luôn báo cáo — luận văn cam kết rõ.

---

<a name="mục-6"></a>
## Mục 6 — Tiling & Tile Selection (Bước 2 + input cho Bước 3)

### 6.1 SAHI — phương pháp nền

**Slicing Aided Hyper Inference**: cắt khung thành ô chồng lấp, chạy detector
trên từng ô ở độ phân giải gốc, merge (Mục 7). Là **baseline** mà DAT so
sánh: cùng mọi thứ, chỉ khác chỗ *ô nào được chạy*.

### 6.2 Số học phóng đại — lý do tiling hoạt động

Mạng luôn resize về `imgsz` cố định, nên ô nhỏ hơn = phóng đại lớn hơn:

```
kích thước vật tại mạng = kích thước thật × (imgsz / tile_size)
```

Vật median 23 px, mạng 640:

| Input | Phóng đại | Vật tới mạng | Cell @ P3 |
|---|---|---|---|
| Khung 1360 px | 0.47× | **10.7 px** | 1.3 |
| Ô 512 px | 1.25× | 28.4 px | 3.6 |
| **Ô 256 px** | **2.50×** | **57.0 px** | **7.1** |
| Ô 128 px | 5.00× | 114 px | 14.3 |

**Câu cần thuộc: ô 256 px đưa vật 23 px tới mạng ở ~57 px — kích thước
detector giỏi.** Sàn cuối bảng: vật tới dưới ~8 px là "sub-stride", biến mất —
tiling không cứu được.

Từ đó quy tắc đặt cỡ ô (được nêu ở Chương 1): chọn cỡ ô sao cho vật tới mạng
gần kích thước detector thành thạo.

### 6.3 Overlap — vì sao và bao nhiêu

```
stride = tile × (1 − overlap)      overlap_px = tile − stride
```

256 px, 20 % overlap → stride 205 px, dải chồng 51 px. Một vật **đảm bảo nằm
trọn trong ≥ 1 ô** chỉ khi hẹp hơn dải chồng. Val p90 = 58.4 px > 51 px →
**~10 % vật thể val có thể bị mọi ô chặn cắt** → ranh giới chỗ boundary-aware
merge (Mục 7.3) phải làm việc. Nhiều overlap = an toàn hơn + đắt hơn.

### 6.4 Empty-tile fraction — con số quan trọng nhất luận văn

Đo trên val, overlap 20 %:

| Cỡ ô | Val | Train (subsample) |
|---|---|---|
| 128 px | 66.6 % | 74.3 % |
| 192 px | 49.3 % | 61.1 % |
| **256 px** | **37.2 %** | 51.1 % |
| 384 px | 18.1 % | 32.5 % |
| 512 px | 6.6 % | 18.9 % |
| 640 px | 2.6 % | 9.9 % |

Hai hiệu ứng kéo cùng chiều: **ô nhỏ tốt cho vật nhỏ và lãng phí nhiều
nhất** — chính là không gian thiết kế của DAT. Tỉ lệ rỗng là **trần tiết
kiệm tuyệt đối**: DAT không thể thu về nhiều hơn phần này bằng cách bỏ vùng
trống.

### 6.5 Đặt lưới và đếm ô

Ảnh 1360×765, ô 256, stride 205:

```
x: 0, 205, 410, 615, 820, 1025 → snap ô cuối flush 1104 → 7 ô
y: 0, 205, 410 → snap ô cuối flush 509 → 4 ô
28 ô
```

Ô cuối snap flush mép để mọi forward pass cùng shape (`_starts()` trong
`uavdet`). Đo trung bình val: **~26 ô/ảnh @ 256**, **7.8 @ 512** — số học
khớp đo lường, sanity check cho báo cáo.

### 6.6 DAT = uniform grid − ô rỗng (dự kiến) + pass density

| Chính sách | Pass/khung (256 px) | GFLOPs/khung |
|---|---|---|
| Full frame @ 640 | 1 | 28.6 |
| Uniform 512 px | ~8 | ~229 |
| **Uniform 256 px** | **~26** | **~744** |
| DAT (lý thuyết: bỏ 37.2 % + density ~3) | ~16–17 | ~470 |

Con số DAT cuối cùng chỉ có khi mạng density chạy thật — nhưng trần tiết
kiệm đã biết: 37.2 % của 744 ≈ **277 GFLOPs/khung**.

---

<a name="mục-7"></a>
## Mục 7 — Merging: tái hợp kết quả các ô (Bước 4)

*Mỗi ô detect độc lập với toạ độ cục bộ; cần (1) đổi về toạ độ ảnh, (2) xoá
trùng lặp, (3) vá vật bị cắt bởi mép ô.*

### 7.1 NMS (Non-Maximum Suppression) — thuật toán nền

Theo từng class:

1. Sắp box theo score giảm dần.
2. Giữ box cao nhất.
3. Xoá box còn lại có IoU với nó vượt ngưỡng (0.5 hoặc 0.7).
4. Lặp với box sống sót kế tiếp.

### 7.2 IoU — đơn vị quyết định của mọi phép xoá/ghép

```
IoU = area(A∩B) / area(A∪B)
```

Đánh giá dùng IoU ≥ ngưỡng để tính một match là TP. Với vật nhỏ, 3 px lệch
trên box 15 px làm IoU rơi từ ~0.8 xuống 0.47 (bảng ở Mục 4.3) — và để đạt
AP75, box 15 px phải đúng trong ~1 px, trong khi annotation vốn không chính
xác đến vậy (label noise đã được ghi nhận). Đây cũng là lý do AP trên VisDrone
thấp một cách *cấu trúc* (Mục 9.3).

### 7.3 Vấn đề riêng của tiling và ba chiến lược

**Vấn đề A — trùng lặp trong vùng overlap:** vật được tìm hai lần, hai box
IoU cao → NMS thường xử lý tốt.

**Vấn đề B — vật bị cắt bởi mép ô:** ô 1 báo nửa trái, ô 2 báo nửa phải, hai
nửa có **IoU ≈ 0 với nhau → NMS giữ cả hai** → mất vật + nhận 2 FP.

| Chiến lược | Cơ chế | Phán quyết (đo trong repo) |
|---|---|---|
| `nms` | IoU NMS thường | strawman — giữ cả hai nửa |
| `nmm` | cluster theo intersection-over-smaller | bắt mảnh vỡ nhưng TP 10 px bị hút vào FP 24 px — **mất ròng** |
| **`boundary_aware`** | đánh dấu cạnh box nằm trên **mép ô nội bộ**, ghép mảnh đối diện qua cùng đường nối thành union, rồi NMS thường | **mặc định** |

Ý tưởng then chốt: box sát **biên ảnh** không bị tiling cắt → cạnh đó không
bao giờ bị đánh dấu; chỉ mép ô *nội bộ* mới tính.

### 7.4 Sau merge: điểm dừng của pipeline

Output cuối: danh sách box + class + confidence trên toạ độ ảnh gốc — đầu
vào của toàn bộ mục đánh giá (Mục 9) và của mục chi phí (Mục 8).

---

<a name="mục-8"></a>
## Mục 8 — Kế toán chi phí: GFLOPs và ngân sách

*Luận văn tồn tại để cắt chi phí — nên chi phí phải được đo và tính đúng.*

### 8.1 Đơn vị

| Thuật ngữ | Định nghĩa |
|---|---|
| FLOP | một phép toán dấu phẩy động |
| **GFLOPs** | 10⁹ FLOP — công việc của **một forward pass** |
| Latency | thời gian một khung, ms |
| FPS | `1000 / latency_ms` |
| Throughput | FPS khi batch — **cao hơn** 1/latency, đừng nhầm |
| Parameters | số trọng số — quyết định bộ nhớ, **không phải** compute |
| FP16 | half precision: nhanh ~2× trên phần cứng phù hợp, suy giảm không đáng kể lúc inference |

Ba đơn vị trong `uavdet/cost.py`, mỗi cái đúng chỗ: `passes` (mọi pass cùng
input size), `input_pixels` (pass thô chạy input nhỏ hơn ô — trường hợp
DAT), `gflops` (= `input_pixels` × hằng số backbone/megapixel).

### 8.2 Quy luật tỷ lệ — nền của mọi lập luận chi phí

Convolution theo số pixel; pixel theo **bình phương cạnh**:

```
320 → 0.25×    640 → 1×    1280 → 4×
```

→ không thể nâng resolution giải quyết vật nhỏ. Đây là lý do bài toán là
bài toán *kỹ thuật* chứ không chỉ *độ chính xác*.

### 8.3 Vì sao mạng density bắt buộc phải rẻ — bảng tranh luận cả luận văn

Uniform 256 px tốn 744 GFLOPs/khung. DAT bỏ 37.2 % ô rỗng (+467 còn lại)
và cộng pass density:

| Chi phí density network | Tổng | Tiết kiệm so với 744 | Phán quyết |
|---|---|---|---|
| 2.9 GFLOPs (ngân sách 1/10) | 470 | **37 %** | thành công |
| 28.6 GFLOPs (pass thô YOLOv8s) | 496 | 33 % | vừa đủ kiểu ClusDet |
| 150 GFLOPs | 617 | 17 % | **dưới vạch thất bại 18.6 %** |
| 280 GFLOPs | 747 | −0.4 % | **tệ hơn không làm gì** |

**Nếu quyết định tốn như hành động thì phương pháp vô nghĩa** — cơ sở cho
tuyên bố của luận văn: density network đạt accuracy nhưng không đạt cost là
**kết quả âm**.

### 8.4 Quy tắc trung thực ("pass thô được tính")

> Một con số DAT bỏ qua pass thô của chính nó không phải tiết kiệm, mà là
> lỗi kế toán.

GFLOPs của density network vào tổng DAT, **mọi lần**. Tương tự, pass whole-
image tuỳ chọn của SAHI cũng vào tổng baseline. Không có ngoại lệ.

### 8.5 Ngân sách và thủ tục đo

- Ngân sách: **≥ 20 FPS trên Jetson Orin Nano @ FP16** (≤ 50 ms/khung) —
  dưới 24.3 FPS của LAF-YOLO đã báo trên cùng thiết bị, chừa biên cho tile
  selection + merging.
- Độ chính xác ngoài phong bì này không tính là gain.
- Thủ tục (`protocol.yaml`): batch 1, 50 warm-up, 200 vòng đo, **cùng máy
  cho mọi phương pháp**. Warm-up tồn tại vì iteration đầu luôn chậm (compile
  kernel, cấp phát bộ nhớ).
- Thiết bị đo là **stretch objective**: không có Jetson → báo GFLOPs +
  tiles/image, đo latency trên accelerator huấn luyện và ghi rõ hoãn đo
  thiết bị.

### 8.6 Từ tiêu chí thành công sang con số

| Mục tiêu | Tiêu chí (Chương 1) | Với số đo (256 px, val) |
|---|---|---|
| Density network | ≥ 90 % occupied-tile recall, ≤ 1/10 chi phí pass bị thay thế | ngân sách ≤ **2.9 GFLOPs** |
| DAT | ≥ 2/3 empty-tile fraction realised, recall chênh ≤ 1.0 AP so uniform | tiết kiệm ≥ **24.8 %** = thành công; 18.6–24.8 % = một phần; < 18.6 % = **tuyên bố thất bại, báo cáo như vậy** |

---

<a name="mục-9"></a>
## Mục 9 — Đánh giá: đo luồng đầu-cuối

### 9.1 Precision / Recall

| | Câu hỏi | Công thức |
|---|---|---|
| Precision | trong các box dự đoán, bao nhiêu thật? | TP/(TP+FP) |
| Recall | trong các vật thật, tìm được bao nhiêu? | TP/(TP+FN) |

Hạ score threshold: recall ↑, precision ↓ → một con số precision vô nghĩa
không kèm ngưỡng.

### 9.2 AP và các biến thể

Quét score từ cao xuống thấp, ghi (recall, precision) mỗi bước → **đường
precision-recall**; AP = diện tích dưới đường cong. COCO nội suy 101 điểm
(recall 0.00...1.00).

| Tên | Định nghĩa |
|---|---|
| AP50 / AP75 | AP với match IoU ≥ 0.50 / 0.75 |
| AP (mAP50-95) | trung bình trên 10 ngưỡng 0.50–0.95 bước 0.05 |
| AR | recall tối đa đạt được, bỏ qua precision |

### 9.3 Vì sao AP VisDrone thấp — số học bắt buộc phải có trong báo cáo

Vật 15 px, detector giỏi, sai 2 px → IoU = 0.60. Trong 10 ngưỡng mAP50-95,
chỉ 0.50/0.55/0.60 pass → **AP tối đa = 0.30 với recall và precision hoàn
hảo**. 7 ngưỡng còn lại **không thể đạt về toán học** ở kích thước đó. Trên
COCO vật lớn, cùng sai số vẫn pass cả 10.

Hiệu chuẩn (thang 0–100):

| Kết quả | Dataset | AP |
|---|---|---|
| Tốt nhất 2022 | AI-TOD-v2 | 24.7 |
| Tốt nhất 2025 (Dome-DETR) | AI-TOD-v2 | 34.6 |
| Dome-DETR tái lập bởi D³R-DETR | AI-TOD-v2 | 28.7 |
| Faster R-CNN R50 | SODA-D | 28.9 |
| Query-based gần đây | COCO | 50+ |

**Kỷ lục thế giới tiny-object là 34.6.** AP ~0.25 không phải thất bại — và
khoảng 4.6 điểm giữa hai hàng liền trên là lý do luận văn **đo lại thay vì
trích dẫn**.

**Bẫy thang đo:** paper báo 0–100, Ultralytics in 0–1. `0.31` ≡ `31.0`.
Chọn một thang, ghi trong mọi caption.

### 9.4 Size-stratified AP — Aim 1 đòi hỏi

Bin theo `sqrt(area)` (chuẩn AI-TOD), phân bố val:

| Bin | Khoảng | Tỉ lệ val |
|---|---|---|
| very_tiny | 2–8 px | 6.0 % |
| tiny | 8–16 px | 24.8 % |
| small | 16–32 px | 37.7 % |
| medium | 32–64 px | 23.2 % |
| large | 64+ px | 8.2 % |

"Vật nhỏ khó" không phải phát hiện; "recall giảm 0.62 → 0.19 giữa bin
16–32 và 8–16" mới là phát hiện.

### 9.5 Occupancy recall — metric riêng của density network

- **Occupied tile** = ô uniform grid chứa ≥ 1 vật annotated.
- **Occupancy recall** = tỉ lệ occupied tile mà mạng density đánh dấu sẽ chạy.
- Tiêu chí: ≥ 90 %. Đây là đếm nhãn tile *bởi GT*, không phải MSE (Mục 5.4).

### 9.6 FPPI — metric cho tác vụ tìm kiếm

**Recall tại FPPI cố định** (protocol: 0.5 và 1.0): ở mức báo động con người
xử lý được, tìm được bao nhiêu phần trăm vật? Class-agnostic mặc định — "có
người ở đây không" quan trọng hơn class head.

### 9.7 TIDE — phân rã lỗi (Aim 1)

Toolbox phân tách lỗi detection thành: **localisation** (box đúng vùng nhưng
IoU不够), **classification**, **duplicate**, **background** (FP), **missed**
(FN). Aim 1 của luận văn: dùng TIDE + stratify theo bin kích thước và mật độ
địa phương để nói **giai đoạn nào của pipeline mất recall, ở cỡ vật nào**,
với các giai đoạn phải giải thích hết shortfall trong 5 %.

### 9.8 Protocol — điều kiện để mọi con số trên có nghĩa

1. Điền mọi trường `null` trong `protocol.yaml`, đặt `frozen_on`, commit
   **trước** lần chạy thật.
2. Mọi thay đổi sau: commit riêng + lý do.
3. Điều kiện tiên quyết: baseline tái tạo trong sai lệch 1.0 AP so số công
   bố, nếu không mọi so sánh sau mất cơ sở.
4. Không tinh chỉnh trên split đánh giá — dùng test-dev hoặc slice held-out
   của train.

---

<a name="mục-10"></a>
## Mục 10 — Triển khai trên thiết bị biên

- **Jetson Orin Nano @ FP16** là thiết bị mục tiêu; ngân sách ≥ 20 FPS
  (Mục 8.5).
- LAF-YOLO (tham chiếu): 24.3 FPS trên cùng thiết bị — cho thấy ngân sách
  khả thi nhưng chật, đúng biên độ để DAT có lý do tồn tại.
- FP16: nhanh ~2×, suy giảm không đáng kể lúc inference.
- Nếu không có thiết bị: GFLOPs + tiles/image + latency trên accelerator
  huấn luyện, hoãn đo thiết bị — luận văn cho phép, nhưng phải ghi rõ.
- Wall-clock từ **mock detector không phải chi phí** (mock không convolution,
  chỉ đo harness).

---

<a name="mục-11"></a>
## Mục 11 — Tổng hợp: mỗi giai đoạn dùng lý thuyết nào

| Giai đoạn pipeline | Lý thuyết quyết định | Mục |
|---|---|---|
| **0. Khung ảnh UAV** | đặc tính vật nhỏ; mất thông tin khi resize (1.3 cell @ P3); phân bố không đều (37.2 % ô rỗng); ràng buộc pin | 1 |
| **Nguồn: VisDrone** | splits; annotation xywh + score/category; ignored regions `iscrowd`; class imbalance; max_det | 2 |
| **1. Density network** | crowd counting → tile selection; "where rẻ hơn what"; Gaussian splatting GT; MSE + trọng số cell ≠ 0; ngưỡng + dilation + explore; bất đối xứng FP/FN; occupancy recall; coverage ceiling | 5 |
| **2. Tile selection** | empty-tile fraction = trần tiết kiệm; ngưỡng density; dilate 2 cell | 5.5, 6.4 |
| **3. Detector trên ô** | ba họ kiến trúc; FPN P2–P5, stride; magnification 57 px @ ô 256; sàn sub-stride ~8 px | 3, 6.2 |
| **4. Huấn luyện detector** | tiled training (+12.7–14.5 AP vs +5.1–6.8); lọc sliver; empty_keep_prob; label assignment IoU/NWD/RFLA/SimD | 4 |
| **5. Merge** | NMS; IoU khắc nghiệt; vật cắt đôi IoU≈0; nms/nmm/boundary_aware | 7 |
| **6. Chi phí** | GFLOPs ∝ pixel ∝ cạnh²; bảng tiết kiệm theo chi phí density (470→747); quy tắc "pass thô được tính"; 20 FPS @ Jetson FP16; thủ tục đo batch1/50/200 | 8 |
| **7. Đánh giá** | PR curve, AP50/AP75/mAP50-95; vì sao AP thấp (3/10 ngưỡng); size-stratified; FPPI; TIDE; thang đo 0–1 vs 0–100 | 9 |
| **8. Triển khai** | FP16; Jetson Orin Nano; không dùng wall-clock của mock | 10 |

### Chuỗi suy luận một dòng

Vật UAV quá nhỏ cho detector COCO (**Mục 1**) → tiling phóng đại vật lên
kích thước detector giỏi (**Mục 6**) → nhưng 37.2 % ô rỗng khiến tiling
uniform lãng phí ~277 GFLOPs/khung (**Mục 6.4, 8.2**) → mạng density quyết
định chỗ có vật, rẻ hơn 1/10 pass nó thay thế (**Mục 5**) → chỉ chạy detector
trên ô được chọn rồi merge boundary-aware (**Mục 7**) → tính *toàn bộ* chi
phí, kể cả pass density (**Mục 8.4**) → báo đường cong recall–cost + phân
rã lỗi TIDE dưới một giao thức cố định trước (**Mục 9**).
