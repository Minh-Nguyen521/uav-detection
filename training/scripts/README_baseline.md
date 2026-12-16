# Baseline tuần 1 — chia ô + YOLOv8s

Đường chạy nhanh để có con số cơ sở đầu tiên trên VisDrone-DET. Không thay thế
`train.py` (torchvision, hai giai đoạn) — `train.py` vẫn là mốc tham chiếu cho
phần so sánh giữa các họ kiến trúc.

```
VisDrone gốc ──make_tiles.py──► tile 256px + nhãn YOLO ──train_yolo.py──► mAP
```

## 1. Sinh tile

Chỉ cần `numpy` + `PIL`. Không cần torch/torchvision/ultralytics/pyyaml, nên
chạy được trên máy không huấn luyện được.

```bash
cd ChuyenNganh/training/scripts

# chạy thử 20 ảnh trước — luôn làm bước này
python3 make_tiles.py --splits val --limit 20 --out /tmp/tiles_test

# chạy thật (train + val)
python3 make_tiles.py --splits train val
# -> ../data/tiles_256/{images,labels}/{train,val}/ và ../data/tiles_256/data.yaml
```

Quy mô đã đo (mặc định 256/0.2, `val` đầy đủ): 548 ảnh → 14.379 ô lưới
(26,2 ô/ảnh) → **9.794 tile ghi ra, 218 MB, 8 giây**. Ngoại suy cho `train`
(6.471 ảnh): khoảng **116k tile, ~2,6 GB, vài phút**. Vừa đủ trong giới hạn
20 GB của `/kaggle/working`.

Kết quả ghi ra đúng bố cục Ultralytics cần:

```
tiles_256/
├── data.yaml                    path / train / val / nc=10 / names 0..9
├── images/train/<stem>_x<X>_y<Y>.jpg
├── images/val/...
├── labels/train/<stem>_x<X>_y<Y>.txt      "<lớp> <cx> <cy> <w> <h>", chuẩn hoá 0..1
└── labels/val/...
```

Tên tile mang theo nguồn gốc (`<ảnh gốc>_x<X>_y<Y>`) nên luôn truy ngược được
về toạ độ trong ảnh gốc — bắt buộc cho bước ghép tile về sau.

### Các tham số thuộc **giao thức** (không đổi tuỳ tiện)

| Tham số | Mặc định | Quyết định |
|---|---|---|
| `--tile` / `--overlap` | `256` / `0.2` | Lưới **giống hệt** `prepare_data.empty_tile_fraction`: bước `round(tile*(1-overlap))`, và nếu ô cuối chưa chạm mép thì thêm một ô sát mép `max(0, w-tile)`. Đổi chỗ này là mọi số liệu tile trong quyển niên luận phải tính lại. |
| `--min-visible` | `0.35` | Hộp bị cắt chỉ được giữ nếu phần còn lại ≥ 35% diện tích hộp **trong ảnh gốc**. Dưới ngưỡng đó, tile chỉ thấy một mẩu (cái cản xe) mà nhãn vẫn ghi `car` — dạy sai. |
| `--empty-keep-prob` | `0.1` | Tile không có vật thể được giữ với xác suất 10%. Bỏ hết → mô hình không bao giờ đoán nền; giữ hết → phí phần lớn epoch cho bầu trời. |
| `--ignore-mode` | `mask` | Vùng ignore của VisDrone (`score=0`, lớp 0 và 11) bị **tô đen** trong tile và **không** sinh nhãn. |
| `--seed` | `0` | RNG được gieo **theo từng ảnh**, nên tập tile giữ lại không phụ thuộc `--limit`, thứ tự tệp, hay chỗ lần chạy trước bị đứt. |

Tham số phụ: `--out`, `--limit N`, `--jpeg-quality 90`, `--overwrite`,
`--data-dir`.

### Hai quyết định cần xác nhận

**1. Vùng ignore: tô đen (`mask`).** YOLO không có khái niệm `iscrowd` như
COCO, nên thông tin "vùng này không tính" chỉ còn chỗ duy nhất để đặt là chính
điểm ảnh. Tô **đen** chứ không tô xám trung bình: xám là màu mặt đường hợp lệ,
còn vùng bị che phải nhìn là biết ngay khi kiểm tra tile bằng mắt.

Hai lựa chọn còn lại, đo trên **toàn bộ 548 ảnh** của `val`:

| `--ignore-mode` | Tile ghi ra | Hộp ghi ra | Vật thể mất hoàn toàn |
|---|---|---|---|
| `mask` (mặc định) | 9.794 | 69.742 | **3 / 38.759 (0,01%)** |
| `keep` | 9.794 | 69.742 | 3 / 38.759 — nhưng dạy mô hình coi vật thể thật là nền |
| `drop-tile` | 8.400 | 46.967 | **11.213 / 38.759 (28,9%)** |

`drop-tile` an toàn nhất về nhiễu nhãn nhưng ném đi gần **29%** vật thể — quá
đắt, vì vùng ignore của VisDrone thường lớn và chạm vào rất nhiều ô. Manifest
có ghi `tiles_mostly_masked`: số tile nền bị tô đen ≥50% diện tích (trên `val`
chỉ có 4/9.794 — không đáng lo).

**2. Ngưỡng `--min-visible 0.35`.** Trên toàn bộ `val`, ngưỡng này loại 13,95%
số **lần xuất hiện** của hộp ở mức tile — nghe rất nhiều. Nhưng vì các ô chồng
lấn 20%, một vật thể bị cắt ở ô này gần như luôn nguyên vẹn ở ô bên cạnh:
chỉ **3 / 38.759 vật thể (0,01%)** biến mất khỏi toàn bộ tập tile. Đó mới là
trần recall thật, và `make_tiles.py` in ra cả hai con số
(`boxes_dropped_boundary` và `objects_never_kept`).

### Nhãn rỗng

Tile nền được ghi kèm một tệp `.txt` **rỗng**. Trong `verify_image_label` của
Ultralytics, tệp nhãn *thiếu* và tệp nhãn *rỗng* cho kết quả như nhau — mảng
nhãn 0 dòng, ảnh thành mẫu nền. Khác biệt duy nhất: tệp thiếu bị đếm vào cảnh
báo "missing labels", làm một lỗi sai đường dẫn trông giống hệt một tile nền
cố ý. Ghi tệp rỗng để giữ được sự phân biệt đó.

## 2. Huấn luyện

```bash
# chạy thử: 1 epoch trên 2% số tile, chỉ để chứng minh đường ống chạy
python3 train_yolo.py --data ../data/tiles_256/data.yaml --smoke

# chạy thật
python3 train_yolo.py \
    --data ../data/tiles_256/data.yaml \
    --model yolov8s.pt --epochs 50 --imgsz 640 --batch 16 \
    --workers 4 --seed 0 --device 0 --max-det 300 \
    --name yolov8s_tile256_seed0

# tiếp tục sau khi phiên Kaggle/Colab bị giết
python3 train_yolo.py --data ../data/tiles_256/data.yaml \
    --name yolov8s_tile256_seed0 --resume
```

Mặc định ghi vào `../checkpoints/yolo/<name>/` (đổi bằng `--project`).
`exist_ok=True`, tức là thư mục run **không** bị tăng số (`name2`, `name3`),
nên `--resume` luôn tìm lại đúng `weights/last.pt`.

Khi `--resume`, epochs/imgsz/batch lấy từ chính checkpoint, **không** lấy từ
dòng lệnh. Đây là chủ ý: âm thầm nhận `--epochs` mới lúc resume sẽ tạo ra một
lần chạy mà manifest mô tả sai.

`--patience 0` (mặc định) tắt early-stopping: giao thức yêu cầu chạy đủ lịch
cố định, dừng sớm làm số epoch khác nhau giữa các lần chạy được đem so sánh.

### `max_det`

Mặc định `300` (đúng mặc định của Ultralytics), áp dụng ở bước validation. Đo
trên tập `val` thật:

| Ngưỡng | Ảnh vượt ngưỡng | Vật thể bị cắt mất |
|---|---|---|
| 300 (Ultralytics) | 3 / 548 (0,55%) | 34 / 38.759 — **0,09%** |
| 100 (torchvision) | 107 / 548 (19,5%) | 4.252 / 38.759 — **11,0%** |

Nên 300 là đủ. Mặc định 100 của torchvision (`train.py`) tự đặt trần recall ở
mức mất ~11% vật thể **trước khi** mô hình kịp sai — hai baseline bị chặn ở hai
ngưỡng khác nhau thì không so sánh được với nhau. Vì vậy `max_det` được ghi vào
manifest.

## 3. Notebook

`../notebooks/kaggle_baseline.ipynb` chạy toàn bộ luồng trên: cài đặt, tìm dữ
liệu, sinh tile, kiểm tra tile bằng mắt, huấn luyện, xem kết quả.

### Đưa mã nguồn lên Kaggle

Notebook **không** clone từ GitHub. Mã nguồn được tải lên Kaggle dưới dạng một
Dataset, làm **một lần duy nhất**; các lần sau chỉ cần bấm "Add Input".

```bash
# chạy ở thư mục NienLuan/ (cha của ChuyenNganh/ và uavdet/)
zip -r nienluan_code.zip uavdet ChuyenNganh/training/scripts \
    ChuyenNganh/training/configs -x '*__pycache__*' '*.pyc'
```

Rồi: Kaggle > Datasets > New Dataset > kéo `nienluan_code.zip` vào > Create.
Trong notebook bấm "Add Input" và chọn dataset đó.

`make_tiles.py` dùng lại `uavdet/uavdet/adapters/visdrone.py`, nên **bắt buộc**
phải có cả `uavdet/` trong file zip — thiếu nó notebook dừng ngay ở ô số 3 kèm
hướng dẫn tải lên. Kaggle tự giải nén; cấu trúc bên trong zip thế nào cũng
được vì ô số 3 tự dò và dựng lại cây thư mục ở `/kaggle/working/code/`.

Khi sửa mã trên máy, tạo **phiên bản mới** của dataset (nút "New Version")
thay vì tạo dataset mới, để notebook không phải đổi Input.

## 4. Manifest

Cả hai script đều ghi manifest vào `../results/` qua `_bootstrap.write_manifest`
(kèm `git_sha`, `git_dirty`, hash của `protocol.yaml`):

* `make_tiles_tile256_ov0.2.json` — mọi tham số CLI, số tile mỗi split,
  `tiles_written` / `tiles_reused` / `tiles_empty_kept`,
  `boxes_dropped_boundary`, `objects_never_kept`, `ignore_regions_masked`,
  `empty_grid_fraction`, số lượng theo lớp, tổng thời gian.
* `train_yolo_<name>.json` — args, args hiệu lực, mAP50 / mAP50-95 / mAP75 /
  precision / recall, mAP theo từng lớp, `max_det`, thời gian, provenance.

**Kiểm tra chéo bắt buộc:** `tiles_per_image` và `empty_grid_fraction` trong
manifest phải khớp với số `prepare_data.py` báo ở cùng `--tile`/`--overlap`.
Lệch nghĩa là lưới đã bị đổi và mọi số liệu tile trong quyển niên luận sai.

```bash
python3 prepare_data.py --splits val --tile 256 --overlap 0.2 --no-convert
```

## 5. Giới hạn

Baseline này đo mAP **trên tile**, không phải trên ảnh gốc. Con số so được với
các bài báo phải đo trên ảnh gốc, tức là ghép kết quả các tile lại
(SAHI-style) — xem `evaluate_tiling.py`. Và chưa được coi bất kỳ kết quả nào là
chính thức cho tới khi `configs/protocol.yaml` có `frozen_on` và đã commit.
