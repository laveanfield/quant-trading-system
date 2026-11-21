# Code & Logic Review: `notebooks/portfolio.ipynb` và `src/portfolio/portfolio.py`

**Phạm vi kiểm tra:**
- [notebooks/portfolio.ipynb](file:///d:/Projects/quant-trading-system/notebooks/portfolio.ipynb) (toàn bộ 9 mục: tham số & dữ liệu, tín hiệu đầu vào & cửa sổ chung, chọn ước lượng hiệp phương sai, danh mục chỉ dựa trên rủi ro & ladder đối chiếu `equal weight`, danh mục dùng tín hiệu, efficient frontier & đóng góp rủi ro tại snapshot cuối `train`, kiểm định độ bền `real/pred` & phí/cửa sổ, chốt & xuất `data/processed/portfolios/selected.json`, bảng kết luận)
- [src/portfolio/portfolio.py](file:///d:/Projects/quant-trading-system/src/portfolio/portfolio.py) (`sample_cov`, `ledoit_wolf_cov`, `ewma_cov`, `estimate_cov`, `equilibrium_returns`, `signal_alpha`, `signal_alpha_panel`, `estimate_ic`, `equal_weight`, `inverse_vol`, `min_variance`, `mean_variance`, `max_sharpe`, `risk_parity`, `long_short_neutral`, `risk_contributions`, `portfolio_profile`, `efficient_frontier`, `window_beta`, `rolling_weights`, `risk_forecast`, `paired_edge`, `selected_signals`)
- [tests/test_portfolio.py](file:///d:/Projects/quant-trading-system/tests/test_portfolio.py) (12 unit test mới cho các hàm tối ưu, hiệp phương sai và edge-case đã sửa)

---

## 1. Tổng quan đánh giá

Khung dựng danh mục và tối ưu hoá trong `portfolio.ipynb` và `portfolio.py` tuân thủ chặt chẽ kỷ luật thống kê và kiến trúc chung của dự án:
- **Khử rò rỉ dữ liệu & bảo vệ tập test:** Khi `USE_TEST = False`, toàn bộ lợi suất được cắt tại `VAL_END` (`2023-12-31`), `estimate_ic` loại bỏ `HORIZON` ngày cuối của `train`, còn `selected_signals()` chặn cứng tín hiệu gắn cờ `use_test = True` hoặc nắm giữ vị thế sau `VAL_END`. Khi `USE_TEST = True`, hàm `design()` ẩn hàng `test` khỏi mọi bảng quyết định và chỉ đọc hàng `test` một lần ở Section 8.
- **Tối ưu hoá ổn định về mặt số học:** Tất cả bài toán tối ưu bậc hai / tỷ số trong `portfolio.py` đều chuẩn hoá ma trận hiệp phương sai theo phương sai trung bình (`_scaled_cov`) trước khi đưa vào `SLSQP` kèm chuỗi ngưỡng hội tụ `SLSQP_FTOLS = (1e-14, 1e-12, 1e-10)`, còn `risk_parity` dùng `L-BFGS-B` kết hợp tinh chỉnh Newton (`_newton_polish`) cho tới khi sai số đóng góp rủi ro dưới `1e-8`.
- **Phân cấp quyết định ("Complexity must beat simplicity"):** Mọi bộ tối ưu phức tạp đều phải chứng minh chênh lệch lợi nhuận sau khi chuẩn hoá độ biến động trên `train` (`paired_edge`) đạt dương với `t_nw >= MIN_EDGE_T` (`1.0`) trên `val`; hoà thì giữ danh mục gốc đơn giản (`equal weight` thắng trong lần chạy hiện tại vì `risk parity` có `edge = -1.220%/năm`, `t_nw = -0.534`).
- **Tách riêng kho xuất khẩu:** Các danh mục xuất vào `data/processed/portfolios/` và [selected.json](file:///d:/Projects/quant-trading-system/data/processed/portfolios/selected.json) nằm tách biệt hoàn toàn khỏi `data/processed/signals/` để `comparison.ipynb` không nạp nhầm.

Tuy vậy, kiểm toán sâu mã nguồn `src/portfolio/portfolio.py` phát hiện **5 lỗi logic / edge-case thực tế** (kèm 1 cải tiến tương thích môi trường Windows). Toàn bộ đã được khắc phục và kiểm chứng bằng `12` test mới trong [tests/test_portfolio.py](file:///d:/Projects/quant-trading-system/tests/test_portfolio.py).

---

## 2. Các lỗi logic đã phát hiện và đã sửa

### 2.1. `max_sharpe` tối đa hoá tỷ số âm bằng cách mua cổ phiếu thua lỗ biến động cao khi các mã dương không đủ vượt trần `w_max`
- **Vị trí:** [`_max_capped_weights`](file:///d:/Projects/quant-trading-system/src/portfolio/portfolio.py#L484-L496) và [`max_sharpe`](file:///d:/Projects/quant-trading-system/src/portfolio/portfolio.py#L499-L546)
- **Nguyên nhân:**
  1. Hàm trước đây chỉ kiểm tra `(m <= 0).all()` để fallback về `min_variance`. Tuy nhiên nếu chỉ có 1 hoặc vài mã có `mu - rf > 0` rất nhỏ trong khi phần còn lại âm sâu và ràng buộc `long_only=True, w_max=0.2` (hoặc `0.1`) ép vốn phải dồn vào cả những mã âm, **mọi danh mục hợp lệ đều có `m @ w < 0`** dù không phải `(m <= 0).all()`. Lúc này tối thiểu hoá `-(m @ w) / sqrt(w' S w)` tương đương **tăng mẫu số `sqrt(w' S w)` lên lớn nhất**, khiến `max_sharpe` bỏ qua các mã ít biến động và mua kịch trần những mã thua lỗ rủi ro cao nhất! (Kiểm chứng thực tế với 10 mã có 1 mã `+0.0001` và 9 mã `-0.01`, `w_max=0.2`: trước khi sửa `max_sharpe` cho độ biến động `0.0176`, gấp đôi `min_variance` `0.0072` và mua nhóm `A6..A9` biến động cao nhất).
  2. Ngoài ra hàm luôn khởi tạo `x0 = min_variance`: nếu `m @ w_mv < 0` trong khi danh mục cận biên trên `m @ w_top > 0` tồn tại (tình huống rất phổ biến với `signal_alpha` có z-score đối xứng quanh 0), SLSQP bắt đầu từ vùng `m @ w < 0` có thể đi về phía biến động cao hoặc kẹt cục bộ thay vì vùng chuẩn quasiconvex `m @ w > 0`.
- **Khắc phục:** Tách helper dùng chung `_max_capped_weights(m, w_max)` (dùng chung cho cả `max_sharpe` và `efficient_frontier`). Khi `long_only=True`, kiểm tra trực tiếp lợi suất vượt trội lớn nhất khả thi `m @ w_top <= 0.0` để fallback sạch về `min_variance`, và khởi tạo `x0 = w_top` mỗi khi `m @ w_mv <= 0.0 < m @ w_top` kèm chặn mẫu số `v = max(float(w @ Z @ w), 1e-18)`.

### 2.2. Sai lệch dấu hiệu hằng số (IEEE-754 cancellation) và thiếu kiểm tra đầu vào trong `signal_alpha` / `signal_alpha_panel`
- **Vị trí:** [`signal_alpha`](file:///d:/Projects/quant-trading-system/src/portfolio/portfolio.py#L189-L221) và [`signal_alpha_panel`](file:///d:/Projects/quant-trading-system/src/portfolio/portfolio.py#L224-L262)
- **Nguyên nhân:** Với điểm số đồng nhất bằng hằng số thập phân (ví dụ `score = 0.3` lặp lại trên 69 mã), sai số dấu phẩy động IEEE-754 khiến `score.std()` ra giá trị khác `0` (~`1.12e-16`) còn `score - score.mean()` ra `~-1.11e-16`. Kết quả là thay vì trả về `NaN` ("không có quan điểm" để `rolling_weights` bỏ qua), hàm gán `z ≈ -0.99` và sinh `alpha` giả khác `0` trên toàn bộ 69 mã! Đồng thời cả hai hàm chưa kiểm tra `horizon >= 1` và `vol_window >= 2`.
- **Khắc phục:** Thêm guard tương đối theo thang đo (`sd <= 1e-12 * max(1.0, max|score|)`) ở cả `signal_alpha` lẫn từng hàng của `signal_alpha_panel` để ép các ngày điểm số hằng số thành `NaN`, cùng validation `ValueError` cho `horizon < 1` và `vol_window < 2`.

### 2.3. `long_short_neutral` sập với `SolverError` khi `beta` đồng nhất hoặc toàn `NaN`, và chấp nhận `target_vol <= 0`
- **Vị trí:** [`long_short_neutral`](file:///d:/Projects/quant-trading-system/src/portfolio/portfolio.py#L618-L687)
- **Nguyên nhân:**
  1. Hàm điền `beta` thiếu bằng `1.0`. Khi toàn bộ `beta` của cửa sổ bằng hằng số (ví dụ `1.0`), hai ràng buộc đẳng thức `sum(w) = 0` và `beta'w = 0` trở nên phụ thuộc tuyến tính (`beta'w = 1 * sum(w)`), làm ma trận Jacobian các ràng buộc của SLSQP bị suy biến hạng (*rank-deficient*) và ném `SolverError: Inequality constraints incompatible` dù nghiệm rất dễ tìm.
  2. Chưa kiểm tra `target_vol > 0`, `w_max > 0`, `gross > 0` (`target_vol = -0.01` vẫn chạy bình thường vì hàm dùng `target_vol**2`).
- **Khắc phục:** Kiểm tra `ValueError` khi `target_vol <= 0`, `w_max <= 0`, hoặc `gross <= 0`; đồng thời chỉ đưa ràng buộc đẳng thức `beta'w = 0` vào danh sách cho SLSQP khi `np.ptp(bvec) > 1e-12 * max(1.0, max|bvec|)`, trong khi vẫn giữ bước kiểm tra hậu nghiệm `abs(bvec @ w) < ...`.

### 2.4. `estimate_ic(..., end=None)` luôn crash `ValueError` dù chú thích cho phép `None`
- **Vị trí:** [`estimate_ic`](file:///d:/Projects/quant-trading-system/src/portfolio/portfolio.py#L265-L305)
- **Nguyên nhân:** Chữ ký hàm ghi `end: str | None = TRAIN_END`, nhưng lại truyền thẳng `end` vào `split_dates(ret.index, end, end, horizon)["train"]`. Bên trong `factors.split_dates`, `pd.Timestamp(None)` trả về `NaT`, khiến bộ lọc `dates <= NaT` trả về `Index` rỗng và hàm luôn ném `ValueError: no IC dates up to None` khi người dùng truyền `end=None`.
- **Khắc phục:** Khi `end is None`, lấy toàn bộ `ret.index.sort_values()`, chỉ gọi `split_dates` (có purge `horizon` ngày cuối) khi `end is not None`, đồng thời kiểm tra `horizon >= 1`.

### 2.5. Bảo vệ biên giá trị trong `ewma_cov`, `efficient_frontier` và `paired_edge`
- **Vị trí:** [`ewma_cov`](file:///d:/Projects/quant-trading-system/src/portfolio/portfolio.py#L101-L127), [`efficient_frontier`](file:///d:/Projects/quant-trading-system/src/portfolio/portfolio.py#L767-L831), [`paired_edge`](file:///d:/Projects/quant-trading-system/src/portfolio/portfolio.py#L1069-L1135)
- **Nguyên nhân & khắc phục:**
  - `ewma_cov`: không kiểm tra `halflife > 0`, số dòng `< 2`, và mẫu số `1 - sum(w^2) > 0`; khi `halflife < 0` hàm vẫn chạy ra trọng số đảo chiều thời gian. Đã thêm `ValueError` đầy đủ.
  - `efficient_frontier`: lặp lại vòng lặp greedy tính `w_top` giống `max_sharpe` và không bảo vệ `w @ S @ w < 0` do làm tròn số hay chia `r / v` khi tài sản phương sai `0` làm `v == 0`. Đã tái sử dụng `_max_capped_weights`, kẹp `max(w @ S @ w, 0.0)` và trả `sharpe = np.nan` khi `v == 0`.
  - `paired_edge`: dùng `.loc[match_on[0]:match_on[1]]` và `.loc[on[0]:on[1]]` trên `both` chưa gọi `.sort_index()`, và chạy `OLS` khi `diff` là hằng số (`std == 0`, ví dụ so hai chuỗi trùng nhau), gây chia `0` / `NaN` không kiểm soát. Đã thêm `.sort_index()` và guard `diff.std(ddof=1) == 0 -> t_nw = float("nan")`.

---

## 3. Các ghi chú thiết kế & tương thích môi trường (không phải lỗi)

1. **Import trực tiếp `LedoitWolf` trong [portfolio.py](file:///d:/Projects/quant-trading-system/src/portfolio/portfolio.py#L48-L55):** Đã chuyển từ `from sklearn.covariance import LedoitWolf` sang `from sklearn.covariance._shrunk_covariance import LedoitWolf` (kèm fallback `try/except`) để tránh kích hoạt chuỗi import qua `_graph_lasso -> sklearn.linear_model -> _sgd_fast` vốn bị chính sách Application Control trên Windows chặn DLL.
2. **Kết quả chạy lại `notebooks/portfolio.ipynb` sau khi sửa `portfolio.py`:** Trên dữ liệu 69 cổ phiếu vốn hoá lớn giai đoạn `2016–2023`, toàn bộ các bảng số liệu, biểu đồ và lựa chọn cuối cùng trong `portfolio.ipynb` **giữ nguyên hoàn toàn** (`ewma` thắng covariance trên `train` giảm `2.7%` vol so với `ledoit_wolf`; `equal weight` giữ ngôi trên `val` với Net Sharpe `0.324` vì `risk parity` có `edge = -1.220%/năm`, `t_nw = -0.534`; Section 5 bỏ qua vì `selected.json = []`; [data/processed/portfolios/selected.json](file:///d:/Projects/quant-trading-system/data/processed/portfolios/selected.json) ghi `['equal weight']`).
3. **Sai khác nhỏ cần biết giữa `portfolio.rolling_weights` và `signal_eval` / `pooled_vols`:**
   - `rolling_weights` neo lịch tái cân bằng theo bội số của `rebalance` tính từ đầu `ret` (`first = -(-first // rebalance) * rebalance`), nên trên một số tín hiệu có ngày bắt đầu không chia hết cho `rebalance`, danh mục quantile ở `Section 5` (`_hold_between_rebalances` neo ở ngày hoạt động đầu) có thể lệch vài ngày so với danh mục tối ưu nếu chưa đồng bộ qua `start` trong `Section 2` (`WINDOW_START`).
   - `equal weight` có `turnover_ann = 0.188` ở `train` (chi phí vào lệnh đầu tiên tại `2016-09-01` khi mở 69 vị thế tổng trọng số `1.0`) và `0.000` ở `val` vì `signal_eval` giữ nguyên trọng số mục tiêu `1/N` không trôi theo giá giữa các kỳ cân bằng.
   - `pooled_vols` trong `portfolio.ipynb` chỉ tính các chu kỳ nắm giữ trọn vẹn nằm gọn trong `[lo, hi]`, nên chu kỳ giao cắt biên `train → val` hay kỳ dở dang cuối năm 2023 được bỏ qua khi tính `real/pred` (khác nhẹ so với `vol_ann` toàn phần trên mọi ngày).

---

## 4. Kết quả kiểm định sau chỉnh sửa

- `ruff check src/portfolio/portfolio.py tests/test_portfolio.py` và `ruff format --check`: **pass**.
- `pydoclint src/portfolio/portfolio.py`: **0 vi phạm**.
- `pytest tests/test_portfolio.py tests/test_signal_eval.py tests/test_factor.py tests/test_preprocessing.py`: **89 passed** (`12/12` test mới trong [tests/test_portfolio.py](file:///d:/Projects/quant-trading-system/tests/test_portfolio.py) pass).
- [notebooks/portfolio.ipynb](file:///d:/Projects/quant-trading-system/notebooks/portfolio.ipynb): **48 cells**, toàn bộ **25 code cells** chạy sạch `1..25` không lỗi, đầy đủ `5` biểu đồ PNG, mục `1–9` đồng bộ hoàn toàn bằng tiếng Anh.
