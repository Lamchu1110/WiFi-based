# ST-DSKPose Full v7

Phiên bản **Full v7** kế thừa trực tiếp bằng chứng thực nghiệm của Full v6 (`776cfc2`, nơi sửa decoder bằng `LeakyReLU(0.1)` + loss `SmoothL1` có trọng số confidence đã xóa hoàn toàn lỗi chết ReLU và giúp vượt HPE-Li gốc trên cả 2 seed WiPose), đồng thời giải quyết 4 nút thắt kỹ thuật còn lại để sẵn sàng đánh giá công bằng trên **cả WiPose 2D và MM-Fi 3D**.

## 1. Nguyên tắc công bằng tuyệt đối

Mọi yếu tố thuộc **training recipe** (`AdamW lr=1e-3, wd=1e-4`, `warmup_cosine` 5 epoch + cosine về `1e-5`, `60 epochs`, `batch_size=8` cửa sổ = `64 frames/update`, `grad_clip=1.0`, split, seeds, primary MSE không trọng số, và metric `PoseMetrics`) được áp dụng **đồng nhất 100%** cho **cả `original` (HPE-Li gốc giữ nguyên 100% kiến trúc) lẫn các biến thể `v7`**.

- Chế độ `--recipe v7` (mặc định) tiệm cận điều kiện hội tụ của file thực chạy tác giả (`att_wipose.py` dùng `AdamW + decay + 60 ep + bs=64`), tránh tình trạng `SGD lr=0.001` constant chưa hội tụ ở epoch 50.
- Chế độ `--recipe v6_sgd` vẫn được giữ nguyên để tái lập đối chứng SGD theo thông số trên giấy của bài báo.

## 2. Bốn nâng cấp cốt lõi của `ST-DSKPose v7` (chỉ áp dụng cho mô hình cải tiến)

1. **Sửa bố trí trục tần số–kênh DSK (`dsk_layout='corrected'`):** Khôi phục đúng cơ chế attention tần số–kênh trong `SKConv` (đã có bằng chứng giảm `-2,81 px` chỉ sau 10 epoch ở v4). Báo cáo công khai cả `active_params` (chỉ tính các tầng chạy trong `forward()`) lẫn `registered_params`.
2. **Mở rộng & ổn định hóa bộ giải mã (`WideStabilizedDecoder` trong `model/wide_decoder.py`):**
   - Thay cổ chai `32 → 64 → J×D` (và `BatchNorm1d`) bằng `in_dim → 128 → LayerNorm → LeakyReLU(0.1) → Dropout(0.1) → 128 → LayerNorm → LeakyReLU(0.1) → J×D` (**bỏ Dropout ngay trước `fc3`**, **bỏ `BatchNorm1d` trong decoder**).
   - Xóa hoàn toàn nút thắt hạng ma trận khi sang **MM-Fi 3D** (`51` đầu ra > `32` chiều ẩn cũ) và loại bỏ dao động thống kê BatchNorm giữa train/eval.
   - Không sửa file gốc `model/utils/regression.py`.
3. **Nâng cấp mô hình hóa thời gian theo trục tư thế (`pose_multiscale_v7`):**
   - **`PoseMultiScaleTCNv7`**: thay `BatchNorm1d` bằng `GroupNorm`, dùng `dilations=(1, 2)` khớp cửa sổ `W=8` (loại nhánh `d=4` dư padding), khởi tạo zero-init residual.
   - **`PoseEmbeddingRefiner`** (`~34K` tham số, zero-init residual): đặt trực tiếp trên chuỗi pose embedding `[B, 128, W]` ngay trước `fc3` để tinh chỉnh quỹ đạo từng khung hình trước khi chiếu ra tọa độ khớp.
   - Tổng **`active_params`** chỉ tăng `+0,357M` (`3,315M → 3,672M`) trên WiPose và đạt **`1,817M`** trên MM-Fi 3D.
4. **Cân bằng `KinematicPoseLoss` v7 (`0.02 / 0.04 / 0.005 / 0.02`, warm-up `5` epoch):**
   - Giữ **Primary MSE không trọng số** trên toàn bộ khớp giống `original`.
   - Các thành phần phụ dùng `SmoothL1(beta=0.05)` + trọng số confidence kẹp `[0, 1]` trên WiPose (tự động tắt trên MM-Fi 3D XYZ): xương `L_bone (0.02)`, vận tốc `L_smooth (0.04)`, đối xứng `L_sym (0.005)`, và **tọa độ tương đối quanh khớp tâm thân `L_rel (0.02)`** (`Neck` trên WiPose / `Pelvis` trên MM-Fi).
   - Đo thực tế trên dự đoán WiPose hội tụ (epoch 49): tỉ lệ norm gradient `||∇aux|| / ||∇MSE|| = 0,229×`, `cos(∇aux, ∇MSE) = +0,329`, `cos(∇total, ∇MSE) = 0,9806` (tỉ trọng loss phụ `~11,2%`, tránh hoàn toàn lỗi quá nặng của v5).

> **Lưu ý khoa học:** Mọi cải tiến trên mới qua kiểm thử đơn vị, đối chiếu parity `original`, preflight gradient và pilot GPU ngắn; **chưa có kết quả huấn luyện đầy đủ 60 epoch × 3 seed để khẳng định độ chính xác cuối cùng**.

---

## 3. Bảng các biến thể đối chứng (Ablation v7)

| Biến thể | DSK | Decoder | TCN + Refiner | Loss phụ | Mục đích |
|---|---|---|---|---|---|
| `original` | `legacy` | `32` `ReLU+BN` gốc | Không | Tắt (MSE thuần) | **HPE-Li nguyên gốc** — đối chứng chính (cùng AdamW/Cosine) |
| `v7_dsk_dec` | `corrected` | `WideStabilized (128)` | Không | Tắt (MSE thuần) | Cô lập đóng góp của sửa DSK + Decoder rộng |
| `v7_tcn` | `corrected` | `WideStabilized (128)` | Có (`v7`) | Tắt (MSE thuần) | Cô lập đóng góp của Pose-TCN + Embedding Refiner |
| `v7_kinematic` | `corrected` | `WideStabilized (128)` | Không | `v7 SmoothL1+conf+L_rel` | Cô lập đóng góp của Kinematic Loss v7 |
| **`v7_full`** (`full`) | **`corrected`** | **`WideStabilized (128)`** | **Có (`v7`)** | **`v7 SmoothL1+conf+L_rel`** | **Mô hình ST-DSKPose Full v7 đầy đủ** |

Preset tiện lợi cho `--variants`:
- `compare_v7`: `original v7_full` (đối chứng trực tiếp nhanh nhất)
- `ablation_v7`: `original v7_dsk_dec v7_tcn v7_kinematic v7_full` (bảng ablation đầy đủ 5 dòng)
- Giữ tương thích ngược: `ablation_v6`, `compare_v6`, `full_v6`, `full_v5`, `decoder_fix`, `loss_fix`.

---

## 4. Lệnh tải và chạy trên máy bên Đài (Windows + RTX 3060)

### 4.1. Clone nhánh v7 vào thư mục mới trên ổ E (giữ nguyên thư mục v5, v6)

```cmd
git clone --branch experiment/full-pose-proposal-v7 --single-branch https://github.com/Lamchu1110/WiFi-based.git "E:\WiFi-based-full-v7"
cd /d "E:\WiFi-based-full-v7"
python verify_package.py
```

### 4.2. WiPose 2D — Recording-Group Split (không rò rỉ dữ liệu, cùng split v5/v6)

```cmd
REM 1) Preflight & Pilot nhanh (kiểm tra GPU, active_params, gradient balance)
python run_full_proposal.py --dataset wipose --dataset-root "E:\Wi-Pose" --mode preflight --variants ablation_v7 --cache off
python run_full_proposal.py --dataset wipose --dataset-root "E:\Wi-Pose" --mode pilot --variants compare_v7

REM 2) Đối chứng công bằng Original vs Full v7 (stage develop, 60 epoch, 3 seed 0 1 2)
python run_full_proposal.py --dataset wipose --dataset-root "E:\Wi-Pose" --mode train --stage develop --variants compare_v7 --epochs 60 --seeds 0 1 2

REM 3) (Tùy chọn) Bảng Ablation tách thành phần v7 (chạy thêm 3 biến thể trung gian)
python run_full_proposal.py --dataset wipose --dataset-root "E:\Wi-Pose" --mode train --stage develop --variants v7_dsk_dec v7_tcn v7_kinematic --epochs 60 --seeds 0 1 2

REM 4) Đánh giá tập TEST giữ nguyên (CHỈ chạy sau khi chốt cấu hình trên validation)
python run_full_proposal.py --dataset wipose --dataset-root "E:\Wi-Pose" --mode train --stage final --variants compare_v7 --epochs 60 --seeds 0 1 2
```

### 4.3. MM-Fi 3D XYZ (và trích 2D XY đối chiếu trực tiếp bài báo gốc ECCV 2024)

Hỗ trợ chọn thẳng split qua `--mmfi-split` (`random_split` = P3-S1; `cross_subject_split` = P3-S2) mà không cần sửa `config.yaml`:

```cmd
REM 1) Preflight & Pilot trên MM-Fi (kiểm tra trước đơn vị nhãn m hay mm!)
python run_full_proposal.py --dataset mmfi --dataset-root "E:\MMFi" --mmfi-label-unit m --mmfi-split random_split --mode preflight --variants compare_v7 --cache off
python run_full_proposal.py --dataset mmfi --dataset-root "E:\MMFi" --mmfi-label-unit m --mmfi-split random_split --mode pilot --variants compare_v7

REM 2) P3-S1 (Random Split) — 60 epoch, 3 seed (develop rồi final test)
python run_full_proposal.py --dataset mmfi --dataset-root "E:\MMFi" --mmfi-label-unit m --mmfi-split random_split --mode train --stage develop --variants compare_v7 --epochs 60 --seeds 0 1 2
python run_full_proposal.py --dataset mmfi --dataset-root "E:\MMFi" --mmfi-label-unit m --mmfi-split random_split --mode train --stage final --variants compare_v7 --epochs 60 --seeds 0 1 2

REM 3) P3-S2 (Cross-Subject Split) — 60 epoch, 3 seed
python run_full_proposal.py --dataset mmfi --dataset-root "E:\MMFi" --mmfi-label-unit m --mmfi-split cross_subject_split --mode train --stage final --variants compare_v7 --epochs 60 --seeds 0 1 2
```

### 4.4. Tiếp tục khi bị gián đoạn (Resume)

```cmd
python run_full_proposal.py --resume-suite "E:\WiFi-based-full-v7\runs_full_proposal_v7\TEN_THU_MUC_SUITE"
```

---

## 5. Tài liệu các phiên bản trước

- [docs/README_V6.md](docs/README_V6.md) · [docs/README_V5.md](docs/README_V5.md) · [docs/README_V4.md](docs/README_V4.md) · [docs/README_V2.md](docs/README_V2.md)
