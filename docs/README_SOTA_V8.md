# ST-DSKPose SOTA Benchmark v8 — Đối sánh Công bằng với 5 Mô hình WiFi-HPE Đương đại

Nhánh **`experiment/sota-benchmark-v8`** kế thừa nguyên vẹn nền tảng **`ST-DSKPose Full v8`** (`78ba1756`, giữ nguyên **100% byte** cho 4 tệp gốc HPE-Li, `model/st_hpe.py`, mọi preset `official_v8` và tạo **`split.json` giống nhau đến từng bit**), bổ sung **5 mô hình SOTA WiFi-HPE đương đại** được triển khai **100% bằng PyTorch thuần** (không cần cài thêm bất kỳ thư viện ngoài nào như `torchvision`, `timm`, `einops`, `cv2`, `torch_geometric`).

Nhờ `split.json` giống tuyệt đối (`Train/`: `1.152` đoạn / `132.847` frame; `Test/`: `288` đoạn / `33.753` frame = `100,00%`, `0` trùng đoạn quay), người dùng **KHÔNG cần chạy lại `official_v8` (đã xong đủ 3 seed `0, 1, 2`)** mà chỉ cần chạy preset `--variants sota_wipose` rồi ghép thẳng vào bảng so sánh SOTA 7 mô hình.

---

## 1. Năm mô hình SOTA đương đại tích hợp (`--variants sota_wipose` / `sota_mmfi`)

Toàn bộ 5 mô hình SOTA được huấn luyện theo **cùng một hợp đồng công bằng hệt như `original_fair_64`**:
- `frame_level_train=True`, `batch_size=64` frame độc lập trộn ngẫu nhiên (`2.076` bước/ep × `60` ep = `124.560` bước/seed — cao hơn nhẹ so với `~124.000` bước của `v8_full`).
- `AdamW(lr=1e-3, weight_decay=1e-4)`, lịch `warmup_cosine` (`5` ep warm-up), `grad_clip=1.0`, hàm loss `MSE(pred, gt)` không trọng số.
- Chấm điểm tại checkpoint cố định `final.pt` (epoch `60`, tuyệt đối không chọn model theo `Test/`) trên **100,00% `33.753` frame `Test/`** + **`test_split50` (`16.877` frame)** + vận tốc/gia tốc nội đoạn + `active_params` + `eval_fps`.

| Biến thể (`sota_wipose`) | Công bố gốc | Kiến trúc cốt lõi (100% Pure PyTorch) | Active Params (WiPose) | Unused Params | VRAM ước tính (`bs=64`) | Thời gian dự kiến / 1 seed (RTX 3060 12GB) |
|---|---|---|---:|---:|---:|---:|
| **`basic_cnn`** | HPE-Li (ECCV 2024, `HPE_basic_cnn.py`) | CNN `7×7` 1 tầng + 2× AvgPool + Regression `32`-dim *(sàn đối chiếu)* | `47.364` (`0,05M`) | `0` | ~0,3 GB | ~5 phút |
| **`sknet_trans`** | HPE-Li (ECCV 2024, `sknet_trans_wipose.py`) | 2 tầng Selective Kernel (dual channel/freq) + `ChannelTransformer` + Regression | `602.564` (`0,60M`) | `0` | ~0,9 GB | ~25–30 phút |
| **`dt_pose`** | DT-Pose (2025, `cseeyangchen/DT-Pose`) | ViT `MAE_Encoder` (`225` patch, 4L/4H, `dim=256`) + `pose_prompt` + 3L GraphConv giải phẫu + 3L Transformer | `4.625.090` (`4,63M`) | `0` | ~1,5 GB | ~1–1,5 giờ |
| **`perunet`** | PerUnet (IEEE Sensors J. 2023) | U-Net 4 tầng (`64→128→256→512→1024`) + Bottleneck Perceptual Multi-Head Attention + đầu hồi quy từng khớp | `34.213.524` (`34,21M`) | `0` | ~3,5 GB | ~1,5–2 giờ |
| **`metafi_pp`** | MetaFi++ / WPFormer (IEEE IoTJ 2023) | ResNet-34 chia sẻ 3 luồng TX (`144×32`, không maxpool) + `ChannelTransformer(512)` + Conv2d decode | `26.522.952` (`26,52M`) | `0` | ~9,0 GB (FP32) / ~4,7 GB (BF16) | ~10–15 giờ (FP32) / ~3–4 giờ (`--precision bf16`) |

*Mốc tham chiếu `official_v8` đã hoàn thành đủ 3 seed (`0, 1, 2`) trên cùng `split.json` (`33.753` frame Test):*
- `HPE-Li` (`original_paper_exact`, `3,32M` active): MPJPE `38,94 ± 0,61 px`, PCK@20 `60,64 ± 0,73%`, Vel `14,22 ± 0,22 px/f`
- `HPE-Li` (`original_fair_64`, `3,32M` active): MPJPE `38,80 ± 1,28 px`, PCK@20 `59,22 ± 1,85%`, Vel `16,13 ± 0,16 px/f`
- `ST-DSKPose v8 (MSE)` (`v8_mse`, `3,97M` active): MPJPE `29,38 ± 0,37 px`, PCK@20 `71,65 ± 0,53%`, Vel `10,30 ± 0,13 px/f`
- **`ST-DSKPose Full v8`** (`v8_full`, `3,97M` active): MPJPE **`26,85 ± 0,55 px`**, PA-MPJPE **`20,36 ± 0,18 px`**, PCK@5 **`35,65 ± 0,28%`**, PCK@20 **`75,24 ± 0,48%`**, PCK@50 **`91,41 ± 0,35%`**, Vel **`9,22 ± 0,04 px/f`**

> **4 tệp gốc của HPE-Li giữ nguyên byte 100% (không chỉnh sửa):** `model/HPE_Wipose.py`, `model/HPE_no_denoiser.py`, `model/utils/SKNet.py`, `model/utils/regression.py` (cùng `model/st_hpe.py`).

---

## 2. Lệnh tải và chạy trên máy bên Đài (Windows CMD + RTX 3060 12GB)

### 2.1. Clone nhánh SOTA vào thư mục mới trên ổ E (giữ nguyên toàn bộ v5–v8 cũ)

```cmd
git clone --branch experiment/sota-benchmark-v8 --single-branch https://github.com/Lamchu1110/WiFi-based.git "E:\WiFi-based-sota-v8"
cd /d "E:\WiFi-based-sota-v8"
python verify_package.py
```

*(Tùy chọn dùng lại cache mmap đã dựng sẵn từ `E:\WiFi-based-full-v8\data\proposal_cache` bằng cờ `--cache-dir "E:\WiFi-based-full-v8\data\proposal_cache"` để tiết kiệm ~5 phút đọc 166.600 file `.mat`!)*

### 2.2. Preflight nhanh (xác nhận GPU + 5/5 mô hình SOTA trước khi train dài)

```cmd
python run_full_proposal.py --recipe v8 --wipose-split official --dataset wipose --dataset-root "E:\Wi-Pose" --mode preflight --stage final --variants sota_wipose --cache off
```

### 2.3. Chạy SOTA WiPose Official 80/20 — Seed 0 trước (khuyến nghị)

- **Cách A — Chạy 4 mô hình nhanh trước (~3–4 giờ, FP32 chuẩn tuyệt đối), rồi chạy `metafi_pp` sau (overnight):**
```cmd
python run_full_proposal.py --recipe v8 --wipose-split official --dataset wipose --dataset-root "E:\Wi-Pose" --cache-dir "E:\WiFi-based-full-v8\data\proposal_cache" --mode train --stage final --variants basic_cnn sknet_trans dt_pose perunet --epochs 60 --seeds 0
```
Sau đó chạy `metafi_pp` (nên dùng `--precision bf16` trên RTX 3060 để giảm từ ~12 giờ xuống ~3–4 giờ, hoặc bỏ `--precision bf16` nếu muốn chạy FP32 qua đêm):
```cmd
python run_full_proposal.py --recipe v8 --wipose-split official --dataset wipose --dataset-root "E:\Wi-Pose" --cache-dir "E:\WiFi-based-full-v8\data\proposal_cache" --mode train --stage final --variants metafi_pp --epochs 60 --seeds 0 --precision bf16
```

- **Cách B — Chạy gộp cả 5 mô hình SOTA trong 1 lệnh duy nhất (FP32 đồng nhất tuyệt đối, chạy xuyên đêm):**
```cmd
python run_full_proposal.py --recipe v8 --wipose-split official --dataset wipose --dataset-root "E:\Wi-Pose" --cache-dir "E:\WiFi-based-full-v8\data\proposal_cache" --mode train --stage final --variants sota_wipose --epochs 60 --seeds 0
```

### 2.4. Chạy bổ sung Seed `1 2` (để chốt trung bình ± độ lệch chuẩn đủ 3 seed khớp với `official_v8`)

```cmd
python run_full_proposal.py --recipe v8 --wipose-split official --dataset wipose --dataset-root "E:\Wi-Pose" --cache-dir "E:\WiFi-based-full-v8\data\proposal_cache" --mode train --stage final --variants basic_cnn sknet_trans dt_pose perunet --epochs 60 --seeds 1 2
python run_full_proposal.py --recipe v8 --wipose-split official --dataset wipose --dataset-root "E:\Wi-Pose" --cache-dir "E:\WiFi-based-full-v8\data\proposal_cache" --mode train --stage final --variants metafi_pp --epochs 60 --seeds 1 2 --precision bf16
```

### 2.5. Tiếp tục khi bị gián đoạn (Resume an toàn theo từng bước)

```cmd
python run_full_proposal.py --resume-suite "E:\WiFi-based-sota-v8\runs_full_proposal_v8\TEN_THU_MUC_SUITE"
```

---

## 3. Tài liệu các phiên bản trước

- [docs/README_V8.md](docs/README_V8.md) · [docs/README_V7.md](docs/README_V7.md) · [docs/README_V6.md](docs/README_V6.md) · [docs/README_V5.md](docs/README_V5.md) · [docs/README_V4.md](docs/README_V4.md) · [docs/README_V2.md](docs/README_V2.md)
