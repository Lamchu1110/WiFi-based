# ST-DSKPose MM-Fi 3D Benchmark (`experiment/mmfi-benchmark`)

Nhánh **`experiment/mmfi-benchmark`** kế thừa nguyên vẹn nền tảng đã thắng tuyệt đối trên WiPose (`experiment/sota-benchmark-v8`, giữ nguyên **100% byte** cho 4 tệp gốc HPE-Li: `HPE_Wipose.py`, `HPE_no_denoiser.py`, `SKNet.py`, `regression.py`) và tinh chỉnh chuyên sâu cho dữ liệu **MM-Fi 3D** (`[3, 114, 10]` → `17 × 3` mét, 30 Hz, 297 frame/đoạn).

---

## 1. Cấu trúc đối chứng công bằng (`--variants official_mmfi`) trên cả 2 Split

Chạy trọn vẹn **cả 2 split chuẩn MM-Fi Protocol 3** (đủ 3 seed `0, 1, 2`, dùng chung 1 bộ **mmap cache `~4,4 GB`**):
1. **`P3-S1` (`protocol3` + `random_split`, 70/30 sequence-disjoint, seed 0)**: Khớp **100% thiết lập bài báo gốc HPE-Li (`main.py` + `config.yaml`)** (`756` đoạn Train / `324` đoạn Test, ~`320.760` frame).
2. **`P3-S2` (`protocol3` + `cross_subject_split`, 32 người Train / 8 người chưa từng thấy Test `S05..S40`)**: Đánh giá tổng quát hóa sang người mới.

| Biến thể (`official_mmfi`) | Vai trò khoa học | Đầu ra & Hợp đồng huấn luyện | Active Params |
|---|---|---|---:|
| **`original_paper_exact`** | Tái lập **nguyên văn 100% bài báo gốc HPE-Li (`main.py`)** | `OriginalHPE` 2D XY, `SGD(lr=0.001, bs=16)`, loss gốc `MSE(Z·pred, Z·gt)/32`, lịch LR gốc, chọn `val50` best `PCK@20` | `~0,83M` |
| **`original_xyz_fair_64`** | Mốc **HPE-Li 3D công bằng** (cùng optimizer/ngân sách với SOTA 3D) | `OriginalHPE` mở `fc3→51` (3D XYZ), `AdamW`, `warmup_cosine`, `64` frame/step, plain MSE 3D, `final.pt` | `~0,83M` |
| **`mmfi_mse`** | **Thuần kiến trúc ST-DSKPose MM-Fi** (tách riêng độ lợi kiến trúc) | 3-Stage Residual DSK + Intra-Frame CSI Aggregator + `PoseSubcarrierTCNv8` (`W=16, d=1,2,4`) + Wide 256 Decoder + Pre-LN Attn + 2-Layer Residual Skeleton GCN + **plain MSE 3D** | `~3,28M` |
| **`mmfi_full`** | **Hệ thống đề xuất hoàn chỉnh** | Kiến trúc hệt `mmfi_mse` + **3D Charbonnier-MPJPE** + 5 ràng buộc động học 3D (`L_bone=0.04`, **`L_bvec=0.08`**, `L_smooth=0.08`, `L_sym=0.015`, `L_rel=0.12`) | `~3,28M` |

Toàn bộ 4 biến thể đều được đánh giá đồng nhất trên **100,00% frame Test** + **`test_split50`** (khớp 50/50 `random_state=41` của `main.py`) + vận tốc/gia tốc nội đoạn + `eval_fps`. Sau khi xong đợt 1, có thể chạy ngay 5 mô hình SOTA 3D (`--variants sota_mmfi`) trên chính `split.json` này mà không cần chạy lại.

---

## 2. Hướng dẫn cài đặt & chạy từ đầu trên máy Ubuntu mới

### Bước 1 — Clone nhánh & cài môi trường (không cần `cv2` / `libGL.so.1`)

```bash
git clone --branch experiment/mmfi-benchmark --single-branch https://github.com/Lamchu1110/WiFi-based.git ~/WiFi-based-mmfi
cd ~/WiFi-based-mmfi

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Cài PyTorch bản CUDA khớp với nvidia-smi (ví dụ cu124 hoặc cu121)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-ubuntu.txt
```

### Bước 2 — Tải / chuẩn bị bộ dữ liệu MM-Fi (chỉ lấy `wifi-csi` + `ground_truth.npy` ≈ `17,7 GB`, tiết kiệm ~65 GB)

* **Cách A — Tải trực tiếp từ Google Drive chính thức của MM-Fi trên Ubuntu:**
```bash
bash scripts/download_mmfi_ubuntu.sh --out ~/datasets/MMFi_Dataset --from-gdrive
```
* **Cách B — Nếu Google Drive bị giới hạn lượt tải (khuyên dùng nếu đã có sẵn `MMFi_Dataset.zip` 83 GB ở máy Windows):**  
  Nén gọn chỉ lấy `wifi-csi` + `ground_truth.npy` thành ~`6 GB` trên máy cũ rồi chuyển sang Ubuntu:
```bash
# Chạy trên máy có sẵn MMFi_Dataset.zip (chỉ cần Python chuẩn, không cần cài thư viện):
python scripts/pack_wifi_only_mmfi.py --src "D:\Downloads\MMFi_Dataset.zip" --dst "D:\Downloads\MMFi_WiFiCSI_only.zip"

# Sau khi copy sang Ubuntu, giải nén chọn lọc (hoặc truyền thẳng --dataset-zip):
bash scripts/download_mmfi_ubuntu.sh --out ~/datasets/MMFi_Dataset --from-zip ~/datasets/MMFi_WiFiCSI_only.zip
```

### Bước 3 — Chạy 1 lệnh duy nhất cho CẢ 2 SPLIT (`P3-S1` + `P3-S2`), đủ 3 seed (`0 1 2`) trong `tmux`

```bash
tmux new -s mmfi
source ~/WiFi-based-mmfi/.venv/bin/activate
cd ~/WiFi-based-mmfi

bash scripts/run_mmfi_both_splits.sh --dataset-root ~/datasets/MMFi_Dataset
```
*(Nếu dùng file ZIP mà không giải nén, thay `--dataset-root ...` bằng `--dataset-zip ~/datasets/MMFi_WiFiCSI_only.zip`.)*

* **Tách khỏi `tmux` để máy chạy ngầm:** bấm `Ctrl+B` rồi bấm `D`.
* **Xem lại tiến độ:** `tmux attach -t mmfi`.
* **Nếu bị mất điện / ngắt giữa chừng:** chạy lại **đúng lệnh `bash scripts/run_mmfi_both_splits.sh ...`** — script tự động nhận diện suite chưa xong và gọi `--resume-suite` chạy tiếp đúng bước `last.pt`!

---

## 3. Tài liệu các phiên bản trước

- [docs/README_SOTA_V8.md](docs/README_SOTA_V8.md) · [docs/README_V8.md](docs/README_V8.md) · [docs/README_V7.md](docs/README_V7.md) · [docs/README_V6.md](docs/README_V6.md) · [docs/README_V5.md](docs/README_V5.md)
