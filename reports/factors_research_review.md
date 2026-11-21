# Code & Logic Review: `notebooks/factors_research.ipynb` và các hàm liên quan

**Phạm vi kiểm tra:**
- [factors_research.ipynb](file:///d:/Projects/quant-trading-system/notebooks/factors_research.ipynb) (toàn bộ 9 section: từ nạp dữ liệu, kiểm tra look-ahead, IC, IC decay, quantile returns, turnover, correlation, split stability, screening table)
- [src/factors/factors.py](file:///d:/Projects/quant-trading-system/src/factors/factors.py) (tất cả builders, validators, combiners được gọi)
- [src/plots/factors.py](file:///d:/Projects/quant-trading-system/src/plots/factors.py) (tất cả 6 hàm vẽ biểu đồ)

---

## 1. Tổng quan đánh giá

Quy trình nghiên cứu trong `factors_research.ipynb` được thiết kế rất chặt chẽ về mặt định lượng:
- **Khóa tập test (`USE_TEST = False`):** Cắt dữ liệu tại `VAL_END` ngay khi load, đảm bảo không có thông tin nào từ test lọt vào các bước đánh giá.
- **Kiểm tra look-ahead thực nghiệm (`lookahead_check`):** Chạy 2 lần (full vs truncated) kèm 2 biến chứng `CONTROL_future_return` và `CONTROL_fullsample_mean`, đồng thời phát hiện và loại trừ `size_proxy` (nhiễm look-ahead từ giá điều chỉnh `auto_adjust=True`).
- **Điều chỉnh tự tương quan chồng lấn (Newey-West HAC):** Tính `ic_t_stat`, `ic_p_value` và `quantile_spread_summary` bằng sai số chuẩn Newey-West với `lags = horizon - 1` và bậc tự do hiệu dụng `n / horizon`.
- **Purge biên split (`split_dates`):** Cắt bỏ `horizon` ngày cuối của mỗi split để forward return của `train` không tràn sang `val`.

Tuy nhiên, khi rà soát sâu code nguồn trong `src/factors/factors.py` và `src/plots/factors.py`, có **4 lỗi logic / edge-case** cần xử lý và một số điểm nhỏ cần lưu ý.

---

## 2. Các lỗi logic đã phát hiện và đã sửa

### 2.1. Lỗi nghiêm trọng: `idiosyncratic_momentum(..., skip=0)` trả về toàn `NaN`
- **Vị trí:** [`idiosyncratic_momentum`](file:///d:/Projects/quant-trading-system/src/factors/factors.py#L329-L395)
- **Nguyên nhân:** Khi truyền `skip=0` (để tắt bỏ qua 1 tháng gần nhất, tương tự `momentum`), dòng `residuals.rolling(0, min_periods=0).sum()` trong pandas trả về toàn bộ `NaN` thay vì `0`. Kết quả `cum - skip_cum` trở thành **100% `NaN`** một cách âm thầm mà không báo lỗi.
- **Khắc phục:**
  - Nếu `skip == 0`, trả về trực tiếp `cum` (`residuals.rolling(lookback, min_periods=lookback).sum()`).
  - Bổ sung kiểm tra `if skip < 0 or skip >= lookback: raise ValueError(...)`.

### 2.2. Thiếu kiểm tra tham số `skip` trong `momentum` (nguy cơ look-ahead âm thầm)
- **Vị trí:** [`momentum`](file:///d:/Projects/quant-trading-system/src/factors/factors.py#L44-L78)
- **Nguyên nhân:** Nếu `skip < 0`, `log_p.shift(skip)` sẽ dịch về tương lai (look-ahead bias). Nếu `skip >= lookback`, công thức `past - start` đảo ngược dấu hoặc ra cửa sổ rỗng.
- **Khắc phục:** Thêm ràng buộc `if skip < 0 or skip >= lookback: raise ValueError(...)` và cập nhật docstring `Raises:`.

### 2.3. Lỗi chia cho 0 tạo `+inf` / `-inf` trong `cross_sectional_zscore`, `value_proxy`, `volume_trend`, `idiosyncratic_momentum`
- **Vị trí:**
  - [`cross_sectional_zscore`](file:///d:/Projects/quant-trading-system/src/factors/factors.py#L397-L414): Khi một ngày có tất cả cổ phiếu bằng nhau (constant row, `std == 0`), `ranked - 0.5` khác `0` nên phép chia cho `0` tạo ra `+inf` thay vì `NaN`.
  - [`value_proxy`](file:///d:/Projects/quant-trading-system/src/factors/factors.py#L276-L305): Khi giá đi ngang hoàn toàn trong cửa sổ (`roll.std() == 0`), có thể sinh `inf`.
  - [`volume_trend`](file:///d:/Projects/quant-trading-system/src/factors/factors.py#L307-L331): Khi `v_short == 0` hoặc `v_long == 0`, `np.log(v_short / v_long)` sinh `-inf` hoặc `inf`.
  - [`idiosyncratic_momentum`](file:///d:/Projects/quant-trading-system/src/factors/factors.py#L384): Khi `mkt_var == 0`, phép chia tạo `inf`.
- **Khắc phục:** Dùng `.where(... > 0)` cho các mẫu số trước khi chia / lấy `log` để trả về `NaN` an toàn.

### 2.4. Edge-case trong `plot_quantile_returns` khi dữ liệu toàn `NaN` hoặc toàn `0`
- **Vị trí:** [`plot_quantile_returns`](file:///d:/Projects/quant-trading-system/src/plots/factors.py#L223-L294)
- **Nguyên nhân:** `lim = 1.25 * float(np.nanmax(np.abs(...))) * 100` sẽ báo lỗi/cảnh báo nếu `qr_mean` toàn `NaN` hoặc bằng `0` (`set_ylim(-0.0, 0.0)`).
- **Khắc phục:** Kiểm tra `np.isfinite(vals).any()` và fallback `lim = 1.0` nếu `lim <= 0`.

---

## 3. Các điểm lưu ý về mặt phương pháp (không phải lỗi code, giữ nguyên theo thiết kế)

1. **`rolling_beta` vs `idiosyncratic_momentum` khi thiếu dữ liệu (`NaN`):**
   - `rolling_beta` tính lợi suất thị trường bằng ghép lãi (`log1p(expm1(returns).mean(axis=1))`), còn `idiosyncratic_momentum` dùng trung bình log return (`returns.mean(axis=1)`). Với lợi suất ngày nhỏ trên 69 cổ phiếu large-cap, độ lệch không đáng kể.
   - Nếu một cổ phiếu có ngày bị `NaN`, `mkt_var` tính trên toàn bộ ngày có giá trị của `mkt`, trong khi `mkt_cov` tính trên giao của ngày có giá trị. Trên tập 69 mã hiện tại (coverage 100% sau warm-up), điều này không ảnh hưởng.
2. **Ma trận tương quan `corr` trong Section 8 (Screening Table):**
   - `off_diag` lấy từ `corr = fx.factor_correlation_matrix(factors)` (tính trên cả `train + val`, và có chứa `size_proxy`). Về mặt chọn lọc thuần túy thì `max_abs_corr` và `twin` chỉ là cột thông tin tham khảo (do `candidates = []`), nhưng nếu mở rộng sau này có thể lọc `corr` chỉ trên `train` và bỏ `LEVEL_BASED`.
3. **Tính toán `cost_drag_pa` trong Section 5:**
   - `turnover_rebal` đã là two-sided turnover của chân Q5 (tối đa `2.0`). Nhân `2 * (COST_BPS / 1e4) * rebalances_per_year` tương ứng với giả định sách Long-Short $1 Long Q5 / $1 Short Q1, chịu phí `COST_BPS` trên cả hai chân với turnover tương đương nhau — khớp với giải thích trong notebook.
