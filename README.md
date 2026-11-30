# ST DSKPose Full v5

Bản triển khai hướng cải tiến đầy đủ: **cửa sổ frame đúng thứ tự → backbone HPE-Li → TCN đa tỉ lệ theo frame → decoder → loss tọa độ, xương, chuyển động và đối xứng với warm-up**.

WiPose native dùng **18 khớp XY**. MM-Fi dùng **17 khớp XYZ**, với đơn vị nhãn được khai báo rõ. Không dùng confidence làm Z. Bản này chưa có benchmark 50 epoch để khẳng định vượt HPE-Li hoặc bảng bài báo.

## Chạy WiPose trước

Dùng môi trường PyTorch CUDA đang hoạt động trên máy train. Cài phần phụ thuộc nếu thiếu:

```powershell
python -m pip install -r requirements.txt -r requirements-wipose.txt
python verify_package.py
python run_full_proposal.py --dataset wipose --dataset-root "E:\Wi-Pose" --mode preflight --variants all
python run_full_proposal.py --dataset wipose --dataset-root "E:\Wi-Pose" --mode pilot --variants all
```

Preflight chạy forward/backward trên train, kiểm tra mọi loss ở trọng số đầy đủ, không cập nhật optimizer. Pilot mặc định chạy 2 epoch trên 32 cửa sổ train và 16 cửa sổ validation, seed 0. Loss phụ ở epoch đầu có trọng số 0, epoch thứ hai có hệ số warm-up 0.1. Đây là kiểm tra pipeline, không phải benchmark.

Sau khi hai bước trên PASS, chạy so sánh chính:

```powershell
python run_full_proposal.py --dataset wipose --dataset-root "E:\Wi-Pose" --mode train --stage develop --epochs 50 --seeds 0 1 2
```

Mặc định chạy **original và full**, mỗi cấu hình train độc lập 50 epoch cho mỗi seed. Tất cả dùng cùng split, danh sách window, frame/update, optimizer và metric. Development chọn checkpoint theo validation MPJPE XY và không đánh giá test.

Muốn đủ ablation, thêm `--variants all`: `original`, `pose_tcn`, `kinematic`, `full`. DSK và pooling đều giữ đường gốc; không đưa DSK corrected vào nhóm này. `kinematic` dùng đủ ba loss phụ nhưng không TCN. `full` bật cả TCN và loss phụ.

Sau khi chốt phương pháp/hyperparameter bằng validation, đánh giá final trong suite mới:

```powershell
python run_full_proposal.py --dataset wipose --dataset-root "E:\Wi-Pose" --mode train --stage final --epochs 50 --seeds 0 1 2
```

Final huấn luyện lại từ đầu trên toàn bộ outer train, lấy cố định epoch 50 và đánh giá test. Không dùng test chọn epoch, loss weights hoặc seed. Không nối checkpoint v4/v3 vào v5.

## Dữ liệu và tính công bằng

WiPose được nhóm bằng schema tên file `action_recording-frameNNN.mat`, rồi sắp numeric frame index. Loader từ chối tên không khớp, frame trùng kể cả nằm ở hai folder, và window vượt khoảng thiếu frame. Schema này là nguồn thứ tự được công bố trong manifest; không có timestamp hay ánh xạ recording sang subject được tự suy đoán. Có thể cung cấp `--sequence-manifest` nếu dùng release khác: JSON có `source_description` và danh sách `frames`, mỗi dòng gồm `path` (ví dụ `Train/walk_001-frame001.mat`), `sequence_id`, `frame_index`.

Gộp inventory Train/Test, chia **70/30 theo recording group**, seed 41. Development lấy 10% nhóm outer train làm validation, seed 17. Tỷ lệ số frame thực tế có thể khác tỷ lệ nhóm. Các nhóm không giao nhau, window không chồng lấn, phần dư/đứt đoạn được thống kê. Đây là protocol theo chuỗi mới, không phải bảng random-frame lịch sử; không so trực tiếp các điểm v3/v4 với v5.

Cấu hình mặc định: W=8, stride=8; batch=4 **window** tương đương 32 frame/update cho cả baseline và full. Eval batch=8 window; SGDM lr=0.001, momentum=0.9, weight_decay=0, learning rate cố định; FP32, không AMP/TF32, không gradient clipping. Các giá trị là điểm khởi đầu có đối chứng, chưa phải hyperparameter tối ưu đã được chứng minh.

Baseline giữ nguyên kiến trúc và forward từng frame của tác giả; xử lý cửa sổ bằng flatten B×W rồi reshape output. Không thêm TCN, sửa DSK, đổi pooling hoặc decoder vào baseline. Full sử dụng MultiScaleDilatedTCN dilation 1/2/4 trên W, fusion khởi tạo output projection bằng 0 để bắt đầu từ cùng backbone. Projection học bước đầu; các nhánh phía trước nhận gradient sau khi projection khác 0. Mô hình dùng cả ngữ cảnh tương lai trong window, không phải causal online.

MSE dùng XY của WiPose (pixel nhân 0.001) hoặc XYZ MM-Fi (mét). Bone: L1 sai số độ dài xương so GT. Smooth: MSE sai số dịch chuyển liên tiếp so GT, không ép người đứng yên. Symmetry: L1 sai số chênh lệch xương trái/phải so GT, không ép hình chiếu 2D có hai bên dài bằng nhau. Trọng số mặc định 0.1/0.05/0.02; warm-up `min(epoch_zero_based/10,1)`. Log lưu thành phần thô, thành phần sau trọng số và aux_scale. Metric đánh giá toàn bộ khớp, không confidence weighting. Chỉ điều chỉnh trọng số bằng validation và tạo suite mới.

## MM-Fi với nhãn XYZ

Dùng thư mục gốc chứa E01/E02/... hoặc `--dataset-zip`. Khai báo đúng đơn vị đã xác minh của ground_truth.npy (`m` hoặc `mm`); runner chuyển mm sang m nếu cần. Ví dụ nếu nhãn là mét:

```powershell
python run_full_proposal.py --dataset mmfi --dataset-root "E:\MMFi" --mmfi-label-unit m --mode preflight --variants all
python run_full_proposal.py --dataset mmfi --dataset-root "E:\MMFi" --mmfi-label-unit m --mode pilot --variants all
python run_full_proposal.py --dataset mmfi --dataset-root "E:\MMFi" --mmfi-label-unit m --mode train --stage develop --variants all --seeds 0 1 2
```

MM-Fi dùng outer train/test từ `dataset_lib/config.yaml` (có thể thay `--config`). Validation được lấy từ outer train theo nhóm, không lấy từ test. Năm cấu hình: original XY, xyz-only, xyz+TCN, xyz+kinematic, full XYZ. So original/full bằng metric XY chung. XYZ chỉ so các model có đầu ra XYZ; metric XYZ của original là null. Mặc định chọn theo cùng MPJPE XY trong development để kiểm soát phép so original/full. Nhóm ablation XYZ riêng có thể dùng `--variants xyz pose_tcn kinematic full --select-metric MPJPE_xyz_mm` và ghi rõ lựa chọn này. Final luôn lấy epoch cuối.

## Tốc độ và lưu kết quả

Mmap cache lưu mỗi frame đã chuẩn hóa một lần; window chỉ lưu chỉ mục, không nhân bản tensor W lần trên đĩa. Development chỉ cache train/validation, không đọc tensor test để tạo cache. Mỗi suite có source snapshot, diff, hash, command, config, môi trường, group/window split, checkpoint, metrics từng epoch, prediction, thời gian và trạng thái lỗi. Log gradient và cập nhật TCN ở các bước được lấy mẫu.

Output ở `runs_full_proposal/`. `comparison.csv` chứa từng seed; `comparison.json` có mean và sample standard deviation, số seed đã hoàn tất, null cho metric không áp dụng. Giữ toàn bộ folder suite, cả những lượt kém hoặc lỗi.

Resume đúng suite bị gián đoạn:

```powershell
python run_full_proposal.py --resume-suite "DUONG_DAN_SUITE_BI_GIAN_DOAN"
```

Runner khôi phục recipe đã lưu, kiểm tra source và split. Muốn đổi loss, window, số epoch, optimizer hoặc kiến trúc phải tạo suite mới. Có thể thử BF16 trên GPU hỗ trợ bằng `--precision bf16`, nhưng cần giữ cùng precision giữa mọi đối chứng và đo lại trước khi chọn; FP32 là mặc định đã kiểm thử.

## Các file chính

- `run_full_proposal.py`: entrypoint đầy đủ, original/full và ablation, ba seed, source/environment/split/log/resume.
- `dataset_lib/proposal_data.py`: sequence inventory, chia theo nhóm, window liên tiếp và mmap cache.
- `model/st_hpe.py`, `model/tcn_block.py`: đường pose-TCN đa tỉ lệ trước decoder.
- `utils/losses.py`, `training.py`: loss XY/XYZ, warm-up và thành phần sau trọng số.
- `test_full_proposal.py`: baseline parity, temporal context, loss, cache/split và resume.

Hướng dẫn v4 cũ được giữ tại [docs/README_V4.md](docs/README_V4.md); các runner lịch sử vẫn có để truy xuất nhưng không phải lệnh chạy proposal đầy đủ này.
