# Nhãn tham khảo do AI gán (KHÔNG phải nhãn của người)

Tạo bằng `python scripts/ai_labels_urfall.py`, phạm vi gồm 11 clip của tập **test UR Fall** (5 FALL, 6 ADL).

| Reviewer | Nguồn |
|---|---|
| `_claude_ai` | Claude (AI) xem bảng ảnh đánh số frame (`reports/labeling_sheets/`, bước 3–6 frame) rồi ghi onset/impact/end |
| `_tac_gia_urfall` | Nhãn gốc trong `urfall-cam0-falls.csv`. Onset là frame đầu tiên mang nhãn 0 (đang ngã), impact là frame đầu tiên mang nhãn 1 (nằm). Bộ nhãn này không có mốc end |

**Giới hạn cần nêu trong báo cáo**
- Đây là nhãn AI, chưa có người kiểm tra lại, nên không thay thế được quy trình hai người gán độc lập ở mục 8.2.
- AI không gán "mù": trước đó đã đọc CSV của tác giả khi xây pipeline.
- Thư mục này có tiền tố `_`, nên `list_reviewers()` bỏ qua nó. Đầu ra ghi ở đây, không ghi vào `data/labels/consensus_*.csv`, nên **không đi vào huấn luyện hay đánh giá**.

**Kết quả** (tol = 5 frame ≈ 0,17 s; so sánh onset và impact)
- Nhãn mức clip khớp 11/11 (100%).
- Onset: AI muộn hơn tác giả, lệch trung bình 8,2 frame (≈ 0,27 s), lớn nhất 11.
- Impact: AI sớm hơn tác giả, lệch trung bình 10,6 frame (≈ 0,35 s), lớn nhất 12.
- Độ lệch **có hệ thống** (luôn cùng chiều) chứ không ngẫu nhiên, nên khả năng cao đến từ khác biệt định nghĩa:
  - Tác giả bắt đầu nhãn "0" ngay khi tư thế bắt đầu mất cân bằng. AI đặt onset ở lúc thân bắt đầu rơi rõ.
  - Nhãn "1" của tác giả nghĩa là đã nằm yên. AI đặt impact ở lúc thân chạm sàn lần đầu.
- Hệ quả: muốn báo cáo độ trễ cảnh báo, phải cố định một định nghĩa mốc trong hướng dẫn gán nhãn (mục 8.1). Trong pipeline hiện tại, thời điểm ngã của UR Fall lấy theo **nhãn tác giả**.
