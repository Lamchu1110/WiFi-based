# ST-DSKPose Full v8 — Đối chứng Công bằng trên Sân nhà Chính thức (WiPose Official 80/20 & MM-Fi 3D)

Phiên bản **Full v8** (`experiment/official-benchmark-v8`) kế thừa toàn bộ nền tảng kiểm chứng của Full v7 (`38480e1`, đã thắng HPE-Li gốc `-10,73 px / -24,56%` MPJPE trên WiPose Recording-Group Split đủ 3 seed), đồng thời xây dựng **hệ thống đối chứng công bằng tuyệt đối trên đúng sân nhà chính thức của bài báo gốc** (`Train/` 80% – `Test/` 20%, đo trên **100,00% từng frame `Test/` = `33.753` frame** lẫn tập con `test_split50` `16.877` frame của `att_wipose.py`) cùng **5 nâng cấp kiến trúc & hàm loss trọng tâm** dựa trực tiếp trên mổ xẻ sai số của v7.

---

## 1. Thiết lập đối chứng công bằng tuyệt đối trên sân nhà tác giả (`--wipose-split official`)

Toàn bộ `official_v8` chạy trên **đúng 100% thư mục `Train/` (`1.152` đoạn quay, `132.847` frame)** và chấm điểm trên **ĐÚNG CÙNG 100,00% từng frame của `Test/` (`288` đoạn quay, `33.753` frame — 0 frame bị bỏ)** lẫn **đúng tập `test_split50` (`16.877` frame, `random_state=41`)** của `att_wipose.py`:

| Biến thể (`official_v8`) | Kiến trúc | Batch & Lịch LR | Hàm Loss | Cách chọn epoch | Mục đích |
|---|---|---|---|---|---|
| **`original_paper_exact`** | `HPEWiPoseModel` nguyên bản (`0.0` parity) | `64` frame rời trộn ngẫu nhiên, `AdamW(1e-3, wd=0.01)` + `LambdaLR(20+30)` nguyên văn | `MSE(conf * pred, conf * gt) / 32` | `max PCK@20` trên `val_split50` *(nguyên văn `att_wipose.py`)* | Tái lập **100% nguyên bản `att_wipose.py`** trên 100% `Test/` & `test_split50` |
| **`original_fair_64`** | `HPEWiPoseModel` nguyên bản (`0.0` parity) | `64` frame rời trộn ngẫu nhiên *(giữ lợi thế BatchNorm)*, `AdamW(1e-3, wd=1e-4)` + `warmup_cosine` | `MSE(pred, gt)` không trọng số | Epoch `60` cố định *(không chạm `Test/`)* | **Bản gốc phong độ mạnh nhất** (đã sửa bug LR âm ở ep 51–59) |
| **`v8_mse`** | **ST-DSKPose v8 đầy đủ** (`3,975M` active) | `8` cửa sổ `W=8` (`64` frame, `RandomOffset`: `2.065 <= 2.076` bước/ep), `AdamW` + `warmup_cosine` | `MSE(pred, gt)` không trọng số | Epoch `60` cố định *(không chạm `Test/`)* | Cô lập **đóng góp thuần của kiến trúc v8** |
| **`v8_full`** | **ST-DSKPose v8 đầy đủ** (`3,975M` active) | `8` cửa sổ `W=8` (`64` frame, `RandomOffset`: `2.065 <= 2.076` bước/ep), `AdamW` + `warmup_cosine` | **`Charbonnier-MPJPE (floor=0.30)` + `Charbonnier KinematicLoss v8`** | Epoch `60` cố định *(không chạm `Test/`)* | **Mô hình ST-DSKPose v8 tối ưu toàn diện** (kiến trúc + loss đề xuất) |

> **4 tệp gốc của HPE-Li giữ nguyên byte 100% (không chỉnh sửa):** `model/HPE_Wipose.py`, `model/HPE_no_denoiser.py`, `model/utils/SKNet.py`, `model/utils/regression.py`.

---

## 2. Năm nâng cấp trọng tâm của `ST-DSKPose v8` (dựa trên mổ xẻ lỗi `v7_full`)

1. **Corrected Residual DSKNet (`sk_residual=True`):** Kích hoạt lại nhánh tắt `unit.shortcut(x)` vốn đã có sẵn trong `SKUnit` (không sửa `model/utils/SKNet.py`, tăng `+0` tham số đăng ký / `+42K` active) kết hợp `dsk_layout='corrected'`.
2. **TCN bảo toàn trục tần số sóng mang con (`PoseSubcarrierTCNv8`):** Chạy `Conv2d` theo trục thời gian `W` trực tiếp trên tensor `[B, C, F, W]` (`F=7` WiPose / `F=28` MM-Fi) thay vì nén trung bình toàn trục tần số như v7; dùng **`padding_mode='replicate'`** xóa hiệu ứng biên zero-padding (`+2,4 px` ở `t=0`) và hỗ trợ mọi độ dài đoạn `W >= 1`.
3. **Bộ giải mã mở rộng có Chú ý thời gian & Đồ thị khớp giải phẫu (`WideStabilizedDecoder v8`, `H=160`):**
   - `Pre-LN TemporalSelfAttentionBlock` (4 heads, learned relative position bias, zero-init residual) kết nối toàn bộ 8 khung trong cửa sổ để giảm sai số tư thế toàn cục (`standup`, `jump`, `walk`, `run`).
   - `PoseEmbeddingRefiner` (`padding_mode='replicate'`, zero-init residual).
   - `SkeletonCouplingHead`: tầng GCN giải phẫu siêu nhẹ (`~75K` tham số, ma trận kề chuẩn hóa `18×18` WiPose / `17×17` MM-Fi + residual adjacency học được, zero-init) giúp truyền thông tin từ vai/khuỷu tay/hông xuống cổ tay và mắt cá.
   - Tổng **`active_params`** gọn nhẹ: **`3,975M`** trên WiPose (vẫn dưới `4,0M`) và **`2,222M`** trên MM-Fi 3D.
4. **Hàm Loss trực tiếp `Charbonnier-MPJPE` + `Floor-Clamped Confidence` + `Charbonnier KinematicLoss`:**
   - Trong `v7`, 1 mình khớp nhiễu `L.Ear` (`conf=0,143`) chiếm tới **36,7% tổng MSE** (`19,6%` gradient), còn `R.Wrist` chỉ nhận `4,4%` gradient.
   - `Charbonnier-MPJPE` ($\varepsilon = 10^{-3}$) tối ưu trực tiếp khoảng cách Euclid từng khớp (khớp 1-1 với MPJPE và giữ gradient sắc nét ở vùng `5–20 px` cho `PCK@5/10/20`), kết hợp trọng số tin cậy có sàn bảo vệ $\text{clamp}(c_j, 0.30, 1.0)$ trên WiPose (và `1.0` không trọng số trên MM-Fi 3D) → hạ chia sẻ gradient `L.Ear` xuống `3,2%`, nâng `R.Wrist` lên `6,7%` mà vẫn học sạch đủ 18 khớp.
   - Toàn bộ 4 thành phần phụ (`L_bone=0.04`, `L_smooth=0.08`, `L_sym=0.015`, `L_rel=0.12`, warm-up `5` ep) đều là khoảng cách Euclid bậc 1 (**bất biến tỉ lệ** giữa WiPose 2D và MM-Fi 3D: `||∇aux||/||∇pri|| ≈ 0,28×`, `cos(∇tot, ∇pri) ≈ 0,974`).
5. **Lấy mẫu cửa sổ dịch pha ngẫu nhiên theo epoch (`RandomOffsetSequenceWindows`) & Đánh giá phủ 100,00% frame (`evaluate_full_coverage`):**
   - Mỗi epoch chọn độ lệch cửa sổ ngẫu nhiên có seed cho từng đoạn quay (`~2.065` bước/ep ≤ `2.076` bước/ep của `att_wipose.py`), đảm bảo mọi frame đi qua đủ mọi vị trí `t=0..7`.
   - Đánh giá dùng cửa sổ trượt gối nhau (`stride = W // 2`) hoàn toàn trong nội bộ từng đoạn test + suy luận trực tiếp các đoạn ngắn `L < W` → phủ **100,00% (`33.753 / 33.753` frame)**, đồng thời tính **vận tốc/gia tốc nội đoạn** công bằng cho cả bản gốc lẫn v8 và báo cáo đủ **`PCK@5, PCK@10, PCK@20, PCK@50`**.

> **Lưu ý khoa học:** Mọi kết quả 60 epoch của v8 chưa chạy trên RTX 3060; hiện mới hoàn tất kiểm thử đơn vị (47/47 PyTorch 2.7 + 38/38 PyTorch 2.13), `test_sanity`, parity `0.0`, preflight GPU và pilot 2 epoch trên dữ liệu Wi-Pose thật.

---

## 3. Lệnh tải và chạy trên máy bên Đài (Windows CMD + RTX 3060)

### 3.1. Clone nhánh v8 vào thư mục mới trên ổ E (giữ nguyên toàn bộ v5, v6, v7)

```cmd
git clone --branch experiment/official-benchmark-v8 --single-branch https://github.com/Lamchu1110/WiFi-based.git "E:\WiFi-based-full-v8"
cd /d "E:\WiFi-based-full-v8"
python verify_package.py
```

### 3.2. Preflight & Pilot nhanh (xác nhận GPU + 100% pipeline trước khi train dài)

```cmd
python run_full_proposal.py --recipe v8 --wipose-split official --dataset wipose --dataset-root "E:\Wi-Pose" --mode preflight --stage final --variants official_v8 --cache off
python run_full_proposal.py --recipe v8 --wipose-split official --dataset wipose --dataset-root "E:\Wi-Pose" --mode pilot --stage develop --variants official_v8
```

### 3.3. Chạy đối chứng 4 mốc trên đúng sân nhà chính thức WiPose (`Train/` 80% → `100% Test/` 20%)

- **Bước 1 (Khuyên chạy trước — 1 seed `0`, ~3,3 giờ để kiểm chứng nhanh kết quả 4 mốc):**
```cmd
python run_full_proposal.py --recipe v8 --wipose-split official --dataset wipose --dataset-root "E:\Wi-Pose" --mode train --stage final --variants official_v8 --epochs 60 --seeds 0
```

- **Bước 2 (Sau khi kiểm tra seed 0 vượt thuyết phục — bổ sung đủ seed `1 2` để chốt 3 seed cho báo cáo, ~6,6 giờ):**
```cmd
python run_full_proposal.py --recipe v8 --wipose-split official --dataset wipose --dataset-root "E:\Wi-Pose" --mode train --stage final --variants official_v8 --epochs 60 --seeds 1 2
```

### 3.4. Chạy MM-Fi 3D XYZ (đối chiếu trực tiếp bảng bài báo gốc `P3-S1` & `P3-S2`)

```cmd
python run_full_proposal.py --recipe v8 --dataset mmfi --dataset-root "E:\MMFi" --mmfi-label-unit m --mmfi-split random_split --mode preflight --stage final --variants compare_v8 --cache off
python run_full_proposal.py --recipe v8 --dataset mmfi --dataset-root "E:\MMFi" --mmfi-label-unit m --mmfi-split random_split --mode train --stage final --variants compare_v8 --epochs 60 --seeds 0 1 2
python run_full_proposal.py --recipe v8 --dataset mmfi --dataset-root "E:\MMFi" --mmfi-label-unit m --mmfi-split cross_subject_split --mode train --stage final --variants compare_v8 --epochs 60 --seeds 0 1 2
```

### 3.5. Tiếp tục khi bị gián đoạn (Resume)

```cmd
python run_full_proposal.py --resume-suite "E:\WiFi-based-full-v8\runs_full_proposal_v8\TEN_THU_MUC_SUITE"
```

---

## 4. Tài liệu các phiên bản trước

- [docs/README_V7.md](docs/README_V7.md) · [docs/README_V6.md](docs/README_V6.md) · [docs/README_V5.md](docs/README_V5.md) · [docs/README_V4.md](docs/README_V4.md) · [docs/README_V2.md](docs/README_V2.md)
