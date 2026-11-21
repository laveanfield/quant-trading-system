# Code & Logic Review: `notebooks/eda_preprocessing.ipynb` và các hàm liên quan

**Phạm vi kiểm tra:**
- [eda_preprocessing.ipynb](file:///d:/Projects/quant-trading-system/notebooks/eda_preprocessing.ipynb) (toàn bộ 12 section: tính toàn vẹn dữ liệu, thống kê mô tả, ADF, ARCH/Ljung-Box/JB, PCA, phân cụm, case study SBUX, ổn định scaler, kiểm tra look-ahead, chia train/val/test & embargo, thiết kế nhãn)
- [src/analysis/diagnostics.py](file:///d:/Projects/quant-trading-system/src/analysis/diagnostics.py)
- [src/data/preprocessing.py](file:///d:/Projects/quant-trading-system/src/data/preprocessing.py)
- [src/analysis/stats.py](file:///d:/Projects/quant-trading-system/src/analysis/stats.py)

---

## 1. Tổng quan đánh giá

`eda_preprocessing.ipynb` và các module hỗ trợ (`diagnostics.py`, `preprocessing.py`, `stats.py`) được xây dựng rất bài bản, đặc biệt ở các điểm sau:
- **Chứng minh tính nhân quả & không self-suppression:** Section 8 giải thích chính xác hiệu ứng self-inclusion trên z-score (công thức giới hạn $\frac{n-1}{\sqrt{n}}$) và ưu điểm breakdown point 50% của `RobustRollingScaler(..., shift=True)`. Section 9 kiểm chứng thực nghiệm qua 30 điểm cắt (`0.00e+00` sai khác cho `RollingScaler` vs `1.0490` cho full-sample).
- **Tính lợi suất danh mục đúng phương pháp:** `equal_weight_portfolio` chuyển từ log return về simple return (`np.expm1`), lấy trung bình đều theo ngày, rồi mới chuyển lại sang log return (`np.log1p`).
- **Tách dữ liệu có embargo:** `time_based_split` cắt đúng `embargo` dòng đầu của `val` và `test` để triệt tiêu rò rỉ cửa sổ trượt qua biên split.
- **Thiết kế nhãn (`make_forward_labels`):** Dịch `-horizon` trên tổng log return trượt, đảm bảo nhãn tại `t` chỉ phản ánh lợi suất `[t+1, t+horizon]`.

Trong quá trình rà soát chi tiết mã nguồn, phát hiện **1 lỗi logic off-by-one** và **2 edge-case cần gia cố** trong `src/analysis/diagnostics.py`.

---

## 2. Các lỗi logic đã phát hiện và đã sửa

### 2.1. Lỗi off-by-one trong `missing_report` (đếm thiếu 1 ngày mất dữ liệu nội bộ)
- **Vị trí:** [`missing_report`](file:///d:/Projects/quant-trading-system/src/analysis/diagnostics.py#L51-L96)
- **Nguyên nhân:** Hàm dùng `first = s.first_valid_index()` để xác định điểm bắt đầu của `inside = s.loc[first:last]`, nhưng sau đó lại trừ đi `1` (`int(inside.isna().sum()) - 1`) với lý do *"bỏ qua NaN đầu tiên do `.shift(1)` khi tính return"*. Tuy nhiên `first_valid_index()` **đã bỏ qua NaN đầu tiên đó rồi**, nên `inside` chỉ chứa các `NaN` thực sự nằm giữa `[first, last]`. Hệ quả là nếu một cổ phiếu bị mất đúng **1 ngày** ở giữa chuỗi (ví dụ tạm ngừng giao dịch), `missing_report` sẽ báo nhầm là `0` ngày thiếu.
- **Khắc phục:** Bỏ phép `- 1`, tính trực tiếp `interior_missing = int(inside.isna().sum()) if first is not None else 0`.

### 2.2. Bảo vệ sai số dấu phẩy động trong `correlation_linkage`
- **Vị trí:** [`correlation_linkage`](file:///d:/Projects/quant-trading-system/src/analysis/diagnostics.py#L328-L352)
- **Nguyên nhân:** `np.sqrt(2 * (1 - corr.to_numpy()))` có thể sinh `NaN` nếu sai số dấu phẩy động làm một phần tử tương quan vượt nhẹ `1.0` (ví dụ `1.0000000000000002` khi hai mã trùng chuỗi).
- **Khắc phục:** Dùng `np.clip(1 - corr.to_numpy(), 0.0, None)` trước khi lấy căn bậc hai.

### 2.3. Edge-case khi chỉ có 1 mã hợp lệ trong `make_forward_labels(..., mode="cross_sectional")`
- **Vị trí:** [`make_forward_labels`](file:///d:/Projects/quant-trading-system/src/analysis/diagnostics.py#L508-L553)
- **Nguyên nhân:** Nếu một ngày chỉ có `n_valid == 1`, `k = 1` nên mã duy nhất vừa thỏa `ranks <= 1` (gán `0.0`), vừa thỏa `ranks > n_valid - 1 = 0` (ghi đè thành `1.0`).
- **Khắc phục:** Thêm `labels = labels.where(n_valid >= 2, axis=0)` để trả về `NaN` khi không đủ ít nhất 2 mã để xếp hạng chéo.

---

## 3. Các điểm lưu ý khác (không ảnh hưởng kết quả hiện tại)

1. **`time_based_split` với `embargo`:** Kiểm tra `int(embargo) != embargo` không chặn trường hợp truyền nhầm kiểu `bool` (`True == 1` trong Python), dù thực tế luôn truyền `int`.
2. **`RollingScaler` và `RobustRollingScaler`:**
   - `_scale_series` đã chặn `scale <= 0` bằng `scale.where(scale > 0)` nên không phát sinh `+-inf` khi cửa sổ phẳng.
   - Đã có sẵn bộ test trong [tests/test_preprocessing.py](file:///d:/Projects/quant-trading-system/tests/test_preprocessing.py) kiểm tra tính nhân quả và embargo.
3. **Tính nhất quán số liệu trong notebook:**
   - Trên 69 mã hiện tại, số ngày thiếu nội bộ thực sự bằng `0`, nên việc sửa lỗi off-by-one trong `missing_report` giữ nguyên toàn bộ kết quả báo cáo của `eda_preprocessing.ipynb`, đồng thời đảm bảo chính xác nếu nạp thêm dữ liệu mới có ngày thiếu đơn lẻ.
