# ST-DSKPose Full v6

Phiên bản v6 xử lý trực tiếp hai điểm nghẽn đã được xác nhận bằng chẩn đoán checkpoint thật của Full v5 (ngày 01/12/2026), đồng thời giữ nguyên mô hình **HPE-Li gốc (`original`)** và giữ nguyên protocol chia dữ liệu theo chuỗi của v5 để so sánh đối chứng công bằng.

## Những gì v6 sửa so với v5

1. **Sửa lỗi chết ReLU ở đầu decoder (chỉ áp dụng cho mô hình cải tiến):**
   - Trong Full v5 seed 1, `94,21%` frame validation có cả 32 đặc trưng sau `FC1` không dương bị `ReLU` đưa về 0, khiến decoder trả ra cùng một tư thế cố định và chặn gradient về TCN/backbone.
   - Bản v6 thay activation của decoder trong các biến thể cải tiến bằng **`LeakyReLU(negative_slope=0.1)`** (không sửa `model/utils/regression.py`, **0 tham số tăng thêm**, giữ nguyên hoàn toàn trọng số khởi tạo khi dùng cùng seed).
   - Mô hình gốc **`original` luôn giữ nguyên `ReLU`** và toàn bộ kiến trúc/forward của HPE-Li tác giả.
2. **Cải tiến hàm `KinematicPoseLoss` để cân bằng gradient và giảm nhiễu nhãn confidence thấp:**
   - Giữ nguyên **`L_mse` không trọng số trên toàn bộ khớp** (khớp objective của `original` và metric `MPJPE` trên đủ 18 khớp).
   - Chuyển 3 thành phần loss phụ (`L_bone`, `L_smooth`, `L_sym`) sang **`SmoothL1 (beta=0.05)`** (bậc hai mượt gần 0 như MSE ở sai số nhỏ < 50 px / 50 mm, tuyến tính chặn nhiễu ở các cú nhảy ngoại lệ 150–400 px).
   - Bật **trọng số theo độ tin cậy nhãn đã kẹp vào `[0, 1]`** cho các loss phụ trên WiPose (`min` của hai đầu mút xương / hai frame liên tiếp / cặp xương đối xứng), giảm ảnh hưởng của các khớp confidence rất thấp (ví dụ tai trái có ~78% nhãn < 0,1 và ~15,5% cặp frame nhảy > 100 px). Trên MM-Fi (nhãn XYZ, không có confidence), loss phụ tự động chạy không trọng số.
   - Cân bằng lại trọng số mặc định của 3 loss phụ thành **`0.02 / 0.02 / 0.005`** (warm-up giữ nguyên 10 epoch), giúp tỉ lệ gradient phụ/MSE tại đầu ra giảm từ `~1,50–1,65×` (v5) về khoảng `~0,13–0,20×` và tăng độ đồng hướng `cos(∇total, ∇MSE)` lên `~0,98–0,99` trên checkpoint thật đã đo.
3. **Tự động giám sát sức khỏe decoder & bộ ablation tách biến:**
   - `metrics.csv`, `validation_metrics.json`, `comparison.json` và `trainability.jsonl` tự ghi `decoder_fc1_pre_all_nonpos_pct`, `decoder_fc1_post_all_zero_pct`, `decoder_fc1_mean_pos_units`, `pred_pose_std_px` và gradient `fc1/fc3` mà không làm đổi RNG hay kết quả huấn luyện.
   - `preflight` đo thêm `aux_over_mse_pred_grad_ratio` và `total_mse_pred_grad_cosine` ngay trên dữ liệu thật trước khi train.

> **Lưu ý khoa học:** Bản v6 đã qua kiểm thử kỹ thuật, kiểm tra gradient, parity baseline gốc và pilot GPU trên WiPose thật, **nhưng chưa có kết quả huấn luyện đầy đủ 50 epoch × 3 seed để khẳng định vượt HPE-Li gốc**. Hiệu quả thực tế phải được xác nhận bằng thực nghiệm đối chứng trên máy train.

---

## Bảng các biến thể đối chứng (Ablation)

| Biến thể | Decoder | TCN giữa frame | Loss phụ | Mục đích |
|---|---|---|---|---|
| `original` | `ReLU` gốc | Không | Tắt (MSE thuần) | **HPE-Li nguyên gốc** — đối chứng chính |
| `full_v5` | `ReLU` gốc | Có (`W=8`) | v5 `L1/MSE` (`0.1/0.05/0.02`, không conf) | Tái lập đối chứng Full v5 |
| `decoder_fix` **(A)** | `LeakyReLU(0.1)` | Có (`W=8`) | v5 `L1/MSE` (`0.1/0.05/0.02`, không conf) | **Tách riêng tác động sửa decoder** |
| `loss_fix` **(B)** | `ReLU` gốc | Có (`W=8`) | v6 `SmoothL1` + conf (`0.02/0.02/0.005`) | **Tách riêng tác động cải tiến loss** |
| `loss_scaled10x` **(B0)** | `ReLU` gốc | Có (`W=8`) | v5 `L1/MSE` giảm 10× (`0.01/0.005/0.002`) | Đối chứng giảm trọng số đơn thuần |
| `full_scaled10x` **(A+B0)** | `LeakyReLU(0.1)` | Có (`W=8`) | v5 `L1/MSE` giảm 10× (`0.01/0.005/0.002`) | Kết hợp sửa decoder + giảm 10× |
| `pose_tcn` | `LeakyReLU(0.1)` | Có (`W=8`) | Tắt (MSE thuần) | Tách riêng pose-TCN (không loss phụ) |
| `kinematic` | `LeakyReLU(0.1)` | Không | v6 `SmoothL1` + conf (`0.02/0.02/0.005`) | Tách riêng loss v6 (không TCN) |
| **`full` (A+B)** | **`LeakyReLU(0.1)`** | **Có (`W=8`)** | **v6 `SmoothL1` + conf (`0.02/0.02/0.005`)** | **Mô hình cải tiến đầy đủ v6** |

Các preset tiện lợi cho `--variants`:
- Mặc định: `original full`
- `ablation_v6`: `decoder_fix loss_fix full` (**khuyên dùng nếu giữ lại kết quả 3 seed `original` v5 cùng protocol**)
- `compare_v6`: `original decoder_fix loss_fix full`
- `all`: `original pose_tcn kinematic decoder_fix loss_fix full` (MM-Fi thêm `xyz`)

---

## Hướng dẫn tải và chạy trên máy bên Đài (Windows + RTX 3060)

### 1. Clone nhánh v6 vào thư mục mới trên ổ E (giữ nguyên thư mục v5 cũ)

Trong **CMD**:

```cmd
git clone --branch experiment/full-pose-proposal-v6 --single-branch https://github.com/Lamchu1110/WiFi-based.git "E:\WiFi-based-full-v6"
cd /d "E:\WiFi-based-full-v6"
python verify_package.py
```

Hoặc trong **PowerShell**:

```powershell
git clone --branch experiment/full-pose-proposal-v6 --single-branch https://github.com/Lamchu1110/WiFi-based.git "E:\WiFi-based-full-v6"
Set-Location -LiteralPath "E:\WiFi-based-full-v6"
python verify_package.py
```

Kết quả cần báo **`PASS`**.

### 2. Kiểm tra dữ liệu thật (Preflight) và Pilot GPU

```cmd
python run_full_proposal.py --dataset wipose --dataset-root "E:\Wi-Pose" --mode preflight --variants compare_v6 --cache off
python run_full_proposal.py --dataset wipose --dataset-root "E:\Wi-Pose" --mode pilot --variants compare_v6
```

### 3. Chạy thử nghiệm phát triển (Validation — giữ tập test chưa chạm tới)

- **Cách 1 — Tiết kiệm thời gian (tái sử dụng 3 seed `original` v5 đã chạy cùng split 41/17, W=8):**
  - Sàng lọc nhanh seed `0` (ổn định) và seed `1` (seed từng collapse ở v5):
    ```cmd
    python run_full_proposal.py --dataset wipose --dataset-root "E:\Wi-Pose" --mode train --stage develop --variants ablation_v6 --epochs 50 --seeds 0 1
    ```
  - Hoặc chạy thẳng đủ **3 seed `0 1 2`** cho cả 3 biến thể A (`decoder_fix`), B (`loss_fix`) và A+B (`full`):
    ```cmd
    python run_full_proposal.py --dataset wipose --dataset-root "E:\Wi-Pose" --mode train --stage develop --variants ablation_v6 --epochs 50 --seeds 0 1 2
    ```
- **Cách 2 — Chạy kèm `original` mới trong cùng một thư mục suite:**
  ```cmd
  python run_full_proposal.py --dataset wipose --dataset-root "E:\Wi-Pose" --mode train --stage develop --variants compare_v6 --epochs 50 --seeds 0 1 2
  ```

### 4. Tiếp tục khi bị gián đoạn (Resume)

```cmd
python run_full_proposal.py --resume-suite "E:\WiFi-based-full-v6\runs_full_proposal_v6\TEN_THU_MUC_SUITE"
```

### 5. Đánh giá test cuối cùng (chỉ chạy sau khi đã chốt cấu hình bằng validation)

```cmd
python run_full_proposal.py --dataset wipose --dataset-root "E:\Wi-Pose" --mode train --stage final --variants original full --epochs 50 --seeds 0 1 2
```

---

## MM-Fi với nhãn 3D XYZ

```cmd
python run_full_proposal.py --dataset mmfi --dataset-root "E:\MMFi" --mmfi-label-unit m --mode preflight --variants compare_v6 --cache off
python run_full_proposal.py --dataset mmfi --dataset-root "E:\MMFi" --mmfi-label-unit m --mode pilot --variants compare_v6
python run_full_proposal.py --dataset mmfi --dataset-root "E:\MMFi" --mmfi-label-unit m --mode train --stage develop --variants compare_v6 --epochs 50 --seeds 0 1 2
```

---

## Protocol & Tính tương thích với v5

- **Split dữ liệu giữ nguyên 100% như v5:** WiPose chia 70/30 theo recording group (`split_seed=41`), tách 10% outer train làm validation (`validation_seed=17`), `W=8`, `stride=8`, `batch_size=4` window (`32 frame/update`), `SGDM lr=0.001, momentum=0.9, weight_decay=0, schedule=constant, FP32`.
- **Metric đánh giá giữ nguyên 100%:** `PoseMetrics` đánh giá trên toàn bộ 18 khớp WiPose (hoặc 17 khớp MM-Fi), không lọc khớp khó.
- **Không dùng lẫn checkpoint v5 để resume vào v6:** `architecture_version=6` và `full_proposal_version=6` buộc tạo suite mới. Kết quả v5 cũ được giữ nguyên để đối chiếu ablation.
- Kết quả lưu tại `runs_full_proposal_v6/`. Khi gửi về máy local phân tích, hãy nén **toàn bộ thư mục suite** (gồm `comparison.csv`, `comparison.json`, `suite_config.json`, `split.json` và đủ các thư mục `seed_0`, `seed_1`, `seed_2` kèm `best.pt`/`last.pt`, `metrics.csv`, `trainability.jsonl`, `validation_predictions.npz`).

Hướng dẫn v5 cũ được lưu tại [docs/README_V5.md](docs/README_V5.md); hướng dẫn v4 tại [docs/README_V4.md](docs/README_V4.md).
