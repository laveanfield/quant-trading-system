# Code & Logic Review: `notebooks/comparison.ipynb` và các hàm liên quan

**Phạm vi kiểm tra:**
- [comparison.ipynb](file:///d:/Projects/quant-trading-system/notebooks/comparison.ipynb) (toàn bộ 10 section: nạp tham số & dữ liệu, kiểm kê tín hiệu & tính tương đồng, factor composite chọn trên train, đồng bộ cửa sổ chung, đánh giá trên cùng thước đo `signal_eval`, kiểm định ngẫu nhiên Monte Carlo 500 lần, chuỗi equity/tương quan, độ nhạy phí & tái cân bằng, cổng lọc & xuất `selected.json`)
- [src/evaluation/signal_eval.py](file:///d:/Projects/quant-trading-system/src/evaluation/signal_eval.py) (`_hold_between_rebalances`, `long_short_weights`, `portfolio_returns`, `turnover`, `net_returns`, `sharpe_ci`, `capm_alpha`, `portfolio_stats`, `evaluate_weights`, `evaluate_signal`, `compare_signals`, `random_scores`)
- [src/evaluation/signal_store.py](file:///d:/Projects/quant-trading-system/src/evaluation/signal_store.py) (`save_signal`, `load_signal`, `list_signals`, `load_signals`, `save_selection`, `load_selection`)

---

## 1. Tổng quan đánh giá

Khung so sánh trong `comparison.ipynb` và hai module hỗ trợ được thiết kế rất chuẩn mực về kỷ luật nghiên cứu định lượng:
- **Đồng bộ điều kiện so sánh:** Căn trên cùng tập ngày hoạt động (`WINDOW_START = 2019-10-04`), cùng lưới điểm hợp lệ `(date, ticker)` cho các tín hiệu dạng điểm số, cùng trễ giao dịch `shift(1)` (quyết định trọng số ở close *t*, ăn lợi suất *t+1*) và cùng mức phí phẳng `COST_BPS`.
- **Chống rò rỉ dữ liệu & bảo vệ tập test:** Chặn cứng trường hợp trộn tín hiệu đã mở test (`use_test` mismatch) hoặc giữ vị thế sau `VAL_END`. Tái lập factor composite chỉ dựa trên `train` IC đã purge, không dùng lại sàng lọc có dính `val` từ `factors_research.ipynb`.
- **Kiểm định vô hiệu (Monte Carlo Null):** Chạy `N_RANDOM = 500` danh mục ngẫu nhiên trên cùng lưới để đặt hiệu năng vào phân phối ngẫu nhiên thay vì chỉ nhìn Sharpe điểm ước lượng (với dải 95% CI rộng `±1.39` trên 501 ngày `val`).
- **Quyết định đóng băng trước khi mở test:** Cổng 5 tiêu chí chốt trước khi nhìn `val` và lưu bất biến vào [selected.json](file:///d:/Projects/quant-trading-system/data/processed/signals/selected.json).

Tuy nhiên, quá trình rà soát sâu mã nguồn của `signal_eval.py` và `signal_store.py` đã phát hiện **5 lỗi logic / edge-case thực tế** (cộng thêm 1 điểm bảo vệ tương thích môi trường đã xử lý trước đó). Tất cả đã được sửa và kiểm chứng bằng bộ unit test mới trong [tests/test_signal_eval.py](file:///d:/Projects/quant-trading-system/tests/test_signal_eval.py).

---

## 2. Các lỗi logic đã phát hiện và đã sửa

### 2.1. Cắt bỏ trùng lặp (Double-purge) IC ở cuối mỗi split trong `evaluate_signal`
- **Vị trí:** [`evaluate_signal`](file:///d:/Projects/quant-trading-system/src/evaluation/signal_eval.py#L481-L497)
- **Nguyên nhân:** Hàm tính `ic = information_coefficient(score, forward_returns(ret, horizon))` trước, khi đó `forward_returns` tự động làm `horizon` dòng cuối của `ret` bị `NaN` và bị `_rowwise_corr(...).dropna()` loại bỏ. Khi `ret` đã cắt ở `VAL_END` (`USE_TEST = False`), `ic.loc[start:end]` của `val` thực tế chỉ còn `480` ngày hợp lệ (đã dừng ở `2023-11-29`, mất 21 ngày cuối). Sau đó code lại cắt tiếp `part.iloc[: max(len(part) - horizon, 0)]`, vô tình **xóa thêm 21 ngày hợp lệ nữa** (`480 → 459` ngày, dừng tận `2023-10-30`).
- **Tác động định lượng:** `val` IC t-stat của `ML logistic_regression` bị lệch từ **`-2.038`** (trên 459 ngày) thành giá trị chính xác **`-2.123`** (`mean_ic = -0.039`, đủ 480 ngày khớp với `factors.split_dates`).
- **Khắc phục:** Purge trên lịch ngày gốc `ret.index` theo từng khoảng `(start, end)` trước khi `reindex` và `dropna` chuỗi `ic`, thống nhất hoàn toàn với `factors.split_dates`.

### 2.2. Sai lệch turnover & bỏ sót phí phiên vào lệnh / biên split trong `evaluate_weights` và `portfolio_stats`
- **Vị trí:** [`portfolio_stats`](file:///d:/Projects/quant-trading-system/src/evaluation/signal_eval.py#L374-L389) và [`evaluate_weights`](file:///d:/Projects/quant-trading-system/src/evaluation/signal_eval.py#L430-L441)
- **Nguyên nhân:**
  1. `evaluate_weights` lọc `to = to[live]` ngay tại `gross.index > active.idxmax()` và cắt `to.loc[start:end]` trước khi truyền vào `portfolio_stats` → `net_returns` dùng `to.shift(1).fillna(0.0)` làm **mất toàn bộ turnover phiên mở vị thế đầu tiên** (khi `active.idxmax()` sinh lợi suất vào ngày `active.idxmax() + 1`, turnover tương ứng của ngày `active.idxmax()` đã bị cắt mất trước khi `.shift(1)`!) và **mất turnover phiên chuyển giao qua biên `train → val`** (phần tử đầu của `val` bị `.shift(1)` điền `0.0`).
  2. `portfolio_stats` lại tính `turnover_ann = turnover_series.mean() * 252` (chưa `.shift(1)`), không khớp với `net_returns` (đã `.shift(1)`), khiến đẳng thức kế toán `net_ret_ann = gross_ret_ann - turnover_ann * cost_bps / 1e4` bị gãy.
- **Tác động định lượng:** Trên `train` của `ML logistic_regression` (`566` ngày), `turnover_ann` tăng từ `26.815` lên chính xác **`27.706`**, và `sharpe_net` chuyển từ `-0.399` sang **`-0.401`** (do trước đó bỏ sót `10 bps` phí vào lệnh đầu tiên ngày `2019-10-04`).
- **Khắc phục:** Giữ nguyên chuỗi `to` đầy đủ trên trục thời gian gốc trước khi truyền vào `portfolio_stats(g, to, cost_bps, market)` để `.shift(1)` dịch đúng từ ngày trước biên; đồng thời tính `traded = turnover_series.shift(1).reindex(gross.index).fillna(0.0)` cho `turnover_ann` để đồng bộ tuyệt đối với `net_returns`.

### 2.3. Lịch tái cân bằng lệ thuộc chỉ số tuyệt đối gây trễ 1–20 ngày trong `_hold_between_rebalances`
- **Vị trí:** [`_hold_between_rebalances`](file:///d:/Projects/quant-trading-system/src/evaluation/signal_eval.py#L47-L58)
- **Nguyên nhân:** Hàm đánh dấu ngày tái cân bằng bằng `np.arange(len(weights)) % rebalance == 0` tính từ dòng `0` của toàn panel (thường gồm hơn 1.000 dòng warm-up toàn `0.0`). Nếu tín hiệu bắt đầu có giá trị tại một chỉ số không chia hết cho `rebalance`, toàn bộ danh mục bị giữ trọng số `0.0` thêm `1` tới `rebalance - 1` ngày vô ích.
- **Tác động định lượng:** Ở Section 8 của `comparison.ipynb`, `first_score` (`2019-10-03`) nằm tại chỉ số dòng `1029`: chia hết cho `21` (`1029 % 21 == 0`) nhưng **không chia hết cho `5` hoặc `10`** (`1029 % 5 == 4`, `1029 % 10 == 9`), nên ở `rebalance = 5` và `rebalance = 10` trước đây tín hiệu bị trễ mất 1 ngày (`turnover_ann` ở `val` cũng lệch nhẹ theo nhịp lưới: `72.75 → 69.89` tại `5d` và `47.14 → 46.10` tại `10d`; `net Sharpe val @0` từ `-0.44 / -0.43` thành `-0.31 / -0.33`).
- **Khắc phục:** Neo điểm gốc chu kỳ `origin` vào dòng đầu tiên có vị thế khác `0.0`: `pos = np.arange(len(weights)) - origin; keep = (pos >= 0) & (pos % rebalance == 0)`.

### 2.4. Rủi ro vị thế lệch một phía (unhedged) & thiếu kiểm tra `q` trong `long_short_weights`
- **Vị trí:** [`long_short_weights`](file:///d:/Projects/quant-trading-system/src/evaluation/signal_eval.py#L61-L89)
- **Nguyên nhân:** Không kiểm tra `0 < q <= 0.5`; nếu một ngày thưa dữ liệu (`n_valid < 1 / q`, ví dụ chỉ có 2 mã khi `q = 0.2`), `rank(pct=True)` cho `{0.5, 1.0}` khiến `long` (`> 0.8`) có 1 mã nhưng `short` (`<= 0.2`) rỗng, biến danh mục long-short thành danh mục **100% net-long**.
- **Khắc phục:** Kiểm tra `0 < q <= 0.5` (`ValueError`) và ép `w = w.where((long.sum(axis=1) > 0) & (short.sum(axis=1) > 0), 0.0)` để giữ trung lập thị trường.

### 2.5. Edge-case trong `sharpe_ci`, `capm_alpha` và tên file dành riêng trong `signal_store.save_signal`
- **Vị trí:** [`sharpe_ci`](file:///d:/Projects/quant-trading-system/src/evaluation/signal_eval.py#L262-L273), [`capm_alpha`](file:///d:/Projects/quant-trading-system/src/evaluation/signal_eval.py#L307-L320), [`save_signal`](file:///d:/Projects/quant-trading-system/src/evaluation/signal_store.py#L130-L135)
- **Nguyên nhân & khắc phục:**
  - `sharpe_ci(..., n_boot > 0)` trên chuỗi thưa (như `pairs` nhiều ngày `0.0`): một block bootstrap toàn số `0` làm `std == 0` → `NaN`, kéo toàn bộ `np.quantile` thành `NaN`. Đã đổi sang `np.where(sd > 0, ..., np.nan)` kết hợp `np.nanquantile`.
  - `capm_alpha` khi `market` hằng số (`std == 0`): `add_constant` chỉ trả về 1 cột nên `fit.params[1]` văng `IndexError`. Đã thêm guard `d.iloc[:, 1].std(ddof=1) == 0` và lọc `RuntimeWarning` khi lợi suất chiến lược bằng `0`.
  - `signal_store.save_signal`: Nếu đặt tên `"selected"` (`slug == "selected"`), hàm sẽ ghi đè nhầm `selected.json` và phá hỏng `list_signals()`. Đã chặn bằng `ValueError` khi `slug == Path(SELECTION_FILE).stem`.

---

## 3. Các điểm lưu ý khác (không phải lỗi code)

1. **`pairs` không qua kiểm định ngẫu nhiên ở Section 6:** Đây là chủ đích thiết kế (tài liệu hóa rõ trong notebook) vì danh mục cointegration thưa có cấu trúc phơi nhiễm hoàn toàn khác danh mục 20/20 liên tục.
2. **Kết luận nghiên cứu không thay đổi:** Sau khi sửa cả 5 lỗi trên, các số liệu trong `comparison.ipynb` giữ nguyên kết luận: không có factor nào đạt ngưỡng `train` ở horizon 21 ngày, cả `ML logistic_regression` (`val` net Sharpe `-0.326`, phân vị ngẫu nhiên `40.4%`) lẫn `pairs | walk-forward | FDR 5%` (`val` net Sharpe `-0.806`) đều trượt cổng lọc, và [selected.json](file:///d:/Projects/quant-trading-system/data/processed/signals/selected.json) ghi `selected = []`.
3. **Import `statsmodels` trực tiếp:** Đã thay `import statsmodels.api as sm` bằng `from statsmodels.regression.linear_model import OLS` (và `add_constant`) trong `signal_eval.py` và `portfolio.py` để tránh DLL statespace không dùng đến bị chặn bởi chính sách Application Control trên Windows.
