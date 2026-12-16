# training/

Phần huấn luyện và đánh giá của niên luận chuyên ngành: *Phát hiện đối tượng
nhỏ trong ảnh chụp từ thiết bị bay không người lái*.

Thư mục này chứa phần chạy trên **dữ liệu thật và mô hình thật**. Phần nguyên
mẫu chạy trên dữ liệu tổng hợp với bộ phát hiện mô phỏng nằm ở `uavdet/`
(thư mục gốc của kho mã), và được tái sử dụng ở đây cho phần chia ô, hợp nhất
kết quả và tính độ đo.

## Bố cục

```
training/
├── configs/
│   └── protocol.yaml     giao thức cố định (xem bên dưới)
├── scripts/              tải dữ liệu, chuyển đổi định dạng, chạy thực nghiệm
├── data/                 bộ dữ liệu đã tải (không đưa vào git)
├── checkpoints/          trọng số mô hình (không đưa vào git)
├── logs/                 nhật ký huấn luyện (không đưa vào git)
└── results/              bảng kết quả dạng json/csv (có đưa vào git)
```

## Giao thức cố định

`configs/protocol.yaml` hiện thực hóa cam kết ở Mục 5 và Mục 7 của quyển niên
luận: **giao thức được cố định trước khi thu thập bất kỳ kết quả nào.**

Đây không phải thủ tục hình thức mà là đóng góp thứ nhất của đề tài. Nhận định
ở Mục 2 là các công trình trong lĩnh vực báo cáo kết quả dưới những cấu hình
khác nhau về độ phân giải đầu vào, lịch huấn luyện, kiến trúc nền và tập phép
tăng cường dữ liệu, nên phần cải thiện do phương pháp không tách được khỏi
phần do khác biệt giao thức.

Quy trình bắt buộc:

1. Điền đầy đủ các trường đang để `null` trong `protocol.yaml`.
2. Đặt `frozen_on` bằng ngày chốt và commit **trước** lần chạy đầu tiên.
3. Mọi thay đổi sau đó phải là một commit riêng, kèm lý do trong thông điệp
   commit.

Điều kiện tiên quyết: nếu kết quả cơ sở không tái tạo được trong sai lệch
1.0 AP so với số liệu đã công bố, mọi so sánh về sau không còn cơ sở.

## Quy trình chạy

```bash
cd ChuyenNganh/training/scripts

python3 env_check.py                      # 1. kiểm tra máy trước khi làm gì
pip install -r ../requirements.txt        # 2. bổ sung pyyaml, torchvision

python3 download_visdrone.py              # 3. tải VisDrone (~1,85 GiB)
python3 download_visdrone.py --check-urls #    (chỉ kiểm tra liên kết)

python3 prepare_data.py                   # 4. chuyển sang COCO + đo thống kê

python3 train.py --arch fasterrcnn --smoke        # 5. chạy thử 20 ảnh
python3 train.py --arch fasterrcnn --seed 0       #    chạy thật

python3 evaluate_tiling.py \
    --checkpoint ../checkpoints/fasterrcnn_visdrone_tile640_seed0.pth
```

| Tệp | Vai trò |
|---|---|
| `env_check.py` | Báo cáo thiết bị tăng tốc, thư viện còn thiếu, dung lượng đĩa |
| `download_visdrone.py` | Tải và giải nén các tập train/val/test-dev, kiểm tra số ảnh |
| `prepare_data.py` | Chuyển sang COCO; đo phân phối kích thước và **tỉ lệ ô rỗng** |
| `train.py` | Huấn luyện trên ô ảnh; ba kiến trúc tương ứng ba họ bộ phát hiện |
| `evaluate_tiling.py` | Chạy các chính sách chia ô, xuất bảng độ chính xác--chi phí |
| `_bootstrap.py` | Nạp `uavdet`, đọc giao thức, ghi thông tin xuất xứ mỗi lần chạy |

Mỗi lần chạy ghi một tệp kê khai vào `results/` gồm mã commit git, mã băm của
`protocol.yaml`, hạt giống ngẫu nhiên, thiết bị và thời gian chạy. Đây là
bằng chứng cho tuyên bố ở Mục 5 rằng giao thức được cố định trước.

Hai điểm trong mã nguồn cần lưu ý, vì chúng là nguồn sai lệch phổ biến:

- `train.py` huấn luyện trên **ô ảnh** chứ không phải ảnh nguyên khung. SAHI
  tăng khoảng 5--7 AP nếu chỉ chia ô khi suy luận, nhưng 13--14 AP khi mô
  hình cũng được tinh chỉnh trên ô. Đây là lựa chọn mặc định, không phải tuỳ
  chọn.
- `build_model()` **không** hiệu chỉnh lại kích thước neo cho đối tượng nhỏ.
  Hiệu chỉnh neo là một cải thiện lớn đã biết, nên nếu chỉ áp dụng cho một
  phương pháp thì phép so sánh mất ý nghĩa. Nếu hiệu chỉnh, phải áp dụng đồng
  nhất cho mọi phương pháp và ghi vào giao thức.

## Trạng thái hiện tại

Đã kiểm tra trên máy hiện tại (`env_check.py`):

| Hạng mục | Kết quả |
|---|---|
| Thiết bị tăng tốc | Apple MPS (không có CUDA) |
| Đã có | `torch` 2.11, `numpy`, `scipy`, `pillow`, `matplotlib` |
| Còn thiếu | `pyyaml`, `torchvision`, `pycocotools`, `ultralytics` |
| Dung lượng trống | 15,9 GiB |
| Bộ dữ liệu | chưa tải |
| Liên kết tải | đã kiểm tra, còn hoạt động: train 1.478 MiB, val 78 MiB, test-dev 297 MiB |

MPS chạy được nhưng chậm, và một số phép toán của torchvision phải lùi về
CPU. Cần cân nhắc dùng GPU phòng thí nghiệm hoặc Google Colab cho các lần
huấn luyện chính thức.

Các bước còn lại:

1. Điền các trường `null` trong `configs/protocol.yaml`, đặt `frozen_on` và
   commit **trước** lần chạy thật đầu tiên. `train.py` sẽ từ chối chạy nếu
   giao thức chưa chốt, trừ khi truyền `--allow-unfrozen`.
2. Chạy `prepare_data.py` và đọc **tỉ lệ ô rỗng**. Đây là trần lợi ích mà
   phương pháp chia ô thích nghi có thể đạt được trên dữ liệu thật. Nguyên
   mẫu mới chỉ kiểm chứng giả thuyết này trên dữ liệu tổng hợp, nơi mức độ
   tập trung được áp đặt sẵn.
3. Hiệu chỉnh bộ phát hiện mô phỏng trong `uavdet/` theo bộ phát hiện thật,
   rồi chạy lại toàn bộ bảng kết quả của nguyên mẫu.
4. Bổ sung họ bộ phát hiện dựa trên truy vấn (DETR/RT-DETR). `torchvision`
   không có DETR nên cần `transformers` hoặc một kho mã riêng.

## Lưu ý về các con số trong quyển niên luận

Hai số liệu trong `main.tex` đã được xác minh là sai và cần sửa trước khi nộp:

- Mức AP tốt nhất trên AI-TOD-v2 không còn là `24,7`. Kết quả hiện tại là
  `34,6` (Dome-DETR-L, ACM MM 2025).
- Máy chủ đánh giá của VisDrone **không** đóng. Nhãn của tập `test-dev` được
  công bố và có thể đánh giá cục bộ; chỉ tập `test-challenge` yêu cầu nộp lên
  máy chủ.

Các sửa đổi này chưa được áp dụng vào `main.tex`.
