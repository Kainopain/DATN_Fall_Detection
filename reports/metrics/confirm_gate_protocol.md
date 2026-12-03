# Bước xác nhận sau ngã + chọn lại điểm vận hành — quy tắc chốt TRƯỚC khi chạy (13/11/2026)

**Bối cảnh.** Mô hình triển khai (GRU, θ = 0,7, k = 1) có precision rất cao trên FallVision (0,995) nhưng recall
chỉ 0,71. Mục tiêu: tăng recall **mà không tăng báo nhầm**, KHÔNG train lại mô hình triển khai.

**Ghi chú thời điểm.** Quy tắc này được viết trước khi có xác suất OOF; lúc viết, `scripts/dump_predictions.py` đang chạy
và chưa có kết quả nào.

## Bước xác nhận (confirm gate)

Khi máy trạng thái đủ k lượt p ≥ θ, chưa báo ALERT ngay mà chờ `confirm_s` giây (vẫn hiển thị SUSPECT):
- nếu trong lúc chờ có **một** lượt suy luận (không kể lượt kích hoạt) thấy người **đứng thẳng** → hủy, về NORMAL;
- hết `confirm_s` mà không thấy đứng thẳng → ALERT (thời điểm cảnh báo = lúc hết chờ);
- pose kém (UNKNOWN) trong lúc chờ không hủy (người nằm sàn hay bị khuất);
- p tụt dưới θ trong lúc chờ không hủy.

**Đứng thẳng** = trung vị 3 frame cuối của window: góc thân < 30° **và** chiều cao bbox ≥ 2,5 × chiều dài thân.
Ngưỡng chọn theo hình học cơ thể, **không quét**. Thống kê mô tả trên dev (train+val): 1% window sau impact
của UR Fall thỏa điều kiện, so với 49% window không ngã của UR Fall.

**Đánh giá offline với clip bị cắt.** Clip FallVision rất ngắn (trung vị 2,9 s): nếu clip hết khi đang chờ thì **tính là ALERT**
tại frame cuối. Như vậy bước xác nhận chỉ loại được cảnh báo khi **thấy** người đứng dậy. Đây là cách tính thận trọng,
không thổi phồng hiệu quả của bước này. Hệ quả: tác dụng thật của bước xác nhận chủ yếu đo được trên UR Fall và clip tự quay.

## Lưới tham số

- θ: lưới hiện có trong `configs/model.yaml` (`threshold_search.thetas`)
- k ∈ {1, 2, 3}
- confirm_s ∈ {0 (tắt), 1,0, 1,5} — giới hạn 1,5 s để độ trễ vẫn dưới mục tiêu 2 s

## Quy tắc chọn (chỉ dùng OOF trên dev = train+val; test KHÔNG tham gia)

Mốc so sánh **B0** là cấu hình đang dùng: θ 0,7, k 1, tắt xác nhận.

Một cấu hình **hợp lệ** nếu thỏa cả ba điều kiện so với B0:
1. FP trên các clip UR Fall dev ≤ của B0;
2. FP trên các clip FallVision dev ≤ của B0;
3. Recall trên UR Fall dev ≥ của B0.

Trong các cấu hình hợp lệ, chọn cấu hình có **recall cao nhất trên toàn bộ dev**. Nếu hòa, xét lần lượt:
1. tổng FP ít hơn;
2. confirm_s nhỏ hơn (độ trễ ngắn hơn);
3. k lớn hơn;
4. θ cao hơn.

Chỉ đổi cấu hình triển khai nếu recall dev tăng **≥ 0,02** so với B0. Nếu không, giữ B0.

**Thông tin thêm, không dùng để quyết định:**
- cấu hình ít FP nhất có recall dev ≥ 0,90 (nếu có), để thấy cái giá phải trả nếu muốn đạt mục tiêu recall của readme;
- recall trên các clip "đánh giá được" (không tính clip ngắn hơn window, vì không mô hình nào bắt được).

Kết quả test chỉ được tính sau khi đã chốt cấu hình, và chỉ để báo cáo.

## Kết quả (13/11/2026)

Nguồn: `scripts/tune_operating_point.py` → `confirm_gate_grid.csv`, `confirm_gate_result.json`.

**Tái lập OOF.** Xác suất OOF (`dump_predictions.py`) cho lại đúng số đã công bố của mô hình triển khai: dev F1 0,777, FP 232.

**Một phần lưới (k = 1, OOF dev).** "R đánh giá được" là recall trên các clip FallVision đủ dài để có ít nhất một window.

| θ | confirm_s | R dev | FP FallVision | FP UR Fall | R UR Fall | R FallVision (đánh giá được) | Hợp lệ |
|---|---|---|---|---|---|---|---|
| 0,3 | 0 | 0,756 | 330 | 14 | 0,84 | 0,861 | không |
| 0,5 | 0 | 0,731 | 278 | 11 | 0,84 | 0,833 | không |
| **0,7** | **0** | **0,697** | **223** | **9** | **0,84** | **0,794** | **B0** |
| 0,7 | 1,0 | 0,678 | 208 | 7 | 0,84 | 0,771 | có |
| 0,5 | 1,0 | 0,712 | 255 | 9 | 0,84 | 0,810 | không |

**Áp quy tắc.** Không có cấu hình hợp lệ nào cho recall dev cao hơn B0, nên **giữ B0**: θ 0,7, k 1, tắt bước xác nhận.

**Diễn giải.**
- Bước xác nhận **có giảm báo nhầm**: ở θ 0,7, FP FallVision giảm từ 223 xuống 208 (−7%), FP UR Fall từ 9 xuống 7.
- Nhưng nó cũng hủy một số cú ngã thật (recall giảm 0,02): người ngã rồi ngồi dậy/đứng dậy nhanh, hoặc mô hình báo sớm khi người chưa chạm sàn.
- Phần FP tiết kiệm được không đủ bù cho việc hạ θ. Đường cong recall–FP gần như không dịch chuyển.
- Recall dev cao nhất trên toàn lưới chỉ là 0,78 (θ 0,1), nên **không có cấu hình nào đạt recall ≥ 0,90 trên dev**.

**Ảnh hưởng của clip ngắn** (báo cáo thêm, không dùng để quyết định):

| | Tất cả clip | Clip đủ dài |
|---|---|---|
| Recall dev FallVision | 0,696 | 0,794 |
| Recall test FallVision | 0,713 | 0,958 |

- Phần lớn khoảng cách đến mục tiêu 90% đến từ clip ngắn hơn cửa sổ 2 s. Camera thật quay liên tục nên không gặp giới hạn này.
- Không nên lấy 0,958 làm con số đại diện: bối cảnh "đứng" của test FallVision dễ hơn dev, nơi recall trên clip đủ dài chỉ là 0,79.

**Giữ lại tính năng.** Bước xác nhận vẫn có trong code (`EngineConfig.confirm_s`, mặc định 0 = tắt). Nên thử lại khi có clip tự quay **dài**: với clip ngắn, phép đo hiện tại bị cắt và chưa phản ánh hết tác dụng của bước này.
