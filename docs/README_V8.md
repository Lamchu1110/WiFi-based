# ST-DSKPose Full v8 — Đối chứng Công bằng trên Sân nhà Chính thức (WiPose Official 80/20 & MM-Fi 3D)

Phiên bản **Full v8** (`experiment/official-benchmark-v8`, commit `78ba1756`) kế thừa toàn bộ nền tảng kiểm chứng của Full v7 (`38480e1`), xây dựng hệ thống đối chứng công bằng tuyệt đối trên đúng sân nhà chính thức WiPose (`Train/` 80% – `Test/` 20%, đo 100,00% `33.753` frame lẫn `test_split50` `16.877` frame) cùng 5 nâng cấp kiến trúc & hàm loss trọng tâm.

Kết quả thực nghiệm đủ 3 seed (`0, 1, 2`) trên RTX 3060 (100,00% Test `33.753` frame):
- `original_paper_exact` (HPE-Li nguyên văn `att_wipose.py`): MPJPE `38,94 ± 0,61 px`, PA-MPJPE `26,65 ± 0,37 px`, PCK@20 `60,64 ± 0,73%`, PCK@50 `85,78 ± 0,56%`, Vel `14,22 ± 0,22 px/f`
- `original_fair_64` (HPE-Li 64 frame + `warmup_cosine`, sửa bug LR âm): MPJPE `38,80 ± 1,28 px`, PA-MPJPE `24,44 ± 0,24 px`, PCK@20 `59,22 ± 1,85%`, PCK@50 `85,54 ± 0,98%`, Vel `16,13 ± 0,16 px/f`
- `v8_mse` (Thuần kiến trúc ST-DSKPose v8 + plain MSE): MPJPE `29,38 ± 0,37 px` (`-24,28%`), PA-MPJPE `21,33 ± 0,10 px`, PCK@20 `71,65 ± 0,53%`, Vel `10,30 ± 0,13 px/f`
- `v8_full` (ST-DSKPose Full v8 + Charbonnier-MPJPE + Charbonnier KinematicLoss): MPJPE **`26,85 ± 0,55 px`** (`-30,80%`), PA-MPJPE **`20,36 ± 0,18 px`**, PCK@5 **`35,65 ± 0,28%`**, PCK@20 **`75,24 ± 0,48%`**, PCK@50 **`91,41 ± 0,35%`**, Vel **`9,22 ± 0,04 px/f`** (`-42,84%`) — thắng **3/3 seed trên cả 10/10 chỉ số**.
