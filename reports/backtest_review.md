# Code & Logic Review: `notebooks/backtest.ipynb` và `src/backtest/engine.py`

**Phạm vi kiểm tra:**
- [notebooks/backtest.ipynb](file:///d:/Projects/quant-trading-system/notebooks/backtest.ipynb) (toàn bộ 9 mục: tham số & thanh khoản, đối chiếu `signal_eval`, chạy thực tế `REALISTIC`, thác chi phí `cost_waterfall`, độ nhạy phí/delay/tái cân bằng, sức chứa vốn `$10M–$10B`, hiệu năng theo năm/khủng hoảng/chế độ thị trường, thử nghiệm ghép sleeve `pairs`, bảng kết luận & điều kiện mở `test`)
- [src/backtest/engine.py](file:///d:/Projects/quant-trading-system/src/backtest/engine.py) (`BacktestConfig`, `BacktestResult`, `prepare_targets`, `dollar_adv`, `load_liquidity`, `run_backtest`, `tear_sheet`, `research_check`, `cost_waterfall`, `sweep`, `thin_rebalances`, `rebalance_sweep`, `capacity_table`, `yearly_table`, `stress_table`, `market_state_table`, `scale_sleeves`, `combine_sleeves`)
- [tests/test_engine.py](file:///d:/Projects/quant-trading-system/tests/test_engine.py) (`10` unit test mới cho đối chiếu `signal_eval`, hạch toán chi phí/thanh khoản, `max_drawdown`, `rebalance_every`, multi-sleeve và các hàm kiểm tra độ bền)
- Đối chiếu thực nghiệm trực tiếp trên danh mục [equal_weight.parquet](file:///d:/Projects/quant-trading-system/data/processed/portfolios/equal_weight.parquet) và [risk_parity.parquet](file:///d:/Projects/quant-trading-system/data/processed/portfolios/risk_parity.parquet) (`USE_TEST = False`, dữ liệu cắt tới `VAL_END = 2023-12-31`)

---

## 1. Tổng quan đánh giá

`engine.py` được thiết kế rất chặt chẽ ở phần lõi mô phỏng:
- **Hạch toán NAV & drift đóng khít:** Công thức cập nhật trọng số sau lợi suất và chi phí `g = h * (1.0 + Rs) / (1.0 + net[s])` bảo toàn chính xác bảng cân đối tài sản của toàn tài khoản qua từng phiên.
- **Kỷ luật chống look-ahead:** `adv` và `sigma` trượt đều `.shift(1)` ([L478-L488](file:///d:/Projects/quant-trading-system/src/backtest/engine.py#L478-L488)), mặc định `delay = 1`, còn `market_state_table` chốt ngưỡng trung vị độ biến động trên giai đoạn `<= TRAIN_END` trước khi dịch 1 phiên ([L1150-L1155](file:///d:/Projects/quant-trading-system/src/backtest/engine.py#L1150-L1155)).
- **Kiến trúc đa sleeve (`scale_sleeves`):** Tách được nhịp tái cân bằng độc lập của từng sleeve trong khi vẫn netting lệnh ngược chiều trên cùng một mã cổ phiếu trước khi chịu phí và giới hạn thanh khoản.

Tuy nhiên, kiểm toán sâu mã nguồn và đối chiếu trên dữ liệu thật của dự án đã phát hiện **4 lỗi logic thực tế** và **1 nhóm lỗ hổng kiểm tra đầu vào / edge-case** (cộng thêm lỗi chuẩn `ruff` / `pydoclint`). Toàn bộ đã được khắc phục và kiểm chứng.

---

## 2. Các lỗi logic đã phát hiện và đã sửa

### 2.1. `tear_sheet` lệch 1 phiên giữa `turnover` / `participation` / `unfilled` với `costs`, và bỏ sót phiên mở vị thế đầu tiên
- **Vị trí:** [`tear_sheet`](file:///d:/Projects/quant-trading-system/src/backtest/engine.py#L621-L709)
- **Nguyên nhân:** Trong [`run_backtest`](file:///d:/Projects/quant-trading-system/src/backtest/engine.py#L409-L600), lệnh khớp cuối ngày `s` ghi nhận `turnover[s]`, `participation[s]`, `unfilled[s]`, nhưng phí giao dịch (`fee`, `impact`) lại được trừ vào ngày `s + 1`. Trong khi đó `live` bắt đầu từ ngày **`first_position + 1`**. Vì trước đây `tear_sheet` cắt trực tiếp theo cùng mask `m = result.live & in_split` mà không `.shift(1)`:
  1. **Gãy đẳng thức kế toán `fee_bps_yr == turnover_ann * fee_bps`:** Trên `equal_weight` (`research(5.0)`), tập `train` từng báo `turnover_ann = 0.0` nhưng `fee_bps_yr = 0.938 bps/năm`.
  2. **Bỏ sót áp lực thanh khoản của phiên mở vị thế đầu tiên:** Khi chạy `realistic($1B, rebalance_every=None)` trên `equal_weight`, ngày vào lệnh `2016-09-01` có `turnover = 0.974`, `unfilled = 0.02594` (2,594% NAV chưa khớp hết) và `part_max = 0.10`, nhưng `tear_sheet` trước đó chỉ báo **`unfilled_max = 0.003485`** (thấp hơn thực tế 7,4 lần) và `turnover_ann = 0.004753`.
- **Khắc phục:** Dịch 1 phiên `traded_turn = result.turnover.shift(1).fillna(0.0)`, `traded_part_max = result.participation["max"].shift(1)`, `traded_unfilled = result.unfilled.shift(1).fillna(0.0)` trước khi lọc theo `m` ([L658-L703](file:///d:/Projects/quant-trading-system/src/backtest/engine.py#L658-L703)).
- **Kết quả sau sửa (dữ liệu thật):**
  - `equal_weight` (`research(5.0)`): `train` cho `turnover_ann = 0.18764`, `fee_bps_yr = 0.938198` (`0.18764 * 5.0 = 0.9382` khớp tuyệt đối).
  - `equal_weight` (`realistic($1B)`): `train` ghi nhận đầy đủ `unfilled_max = 0.02594`, `part_max = 0.10`, `turnover_ann = 0.187661`, `fee_bps_yr = 0.938306`.

### 2.2. `research_check` bị lỗi thời so với `signal_eval.evaluate_weights` sau bản vá trước
- **Vị trí:** [`research_check`](file:///d:/Projects/quant-trading-system/src/backtest/engine.py#L712-L762)
- **Nguyên nhân:** Sau commit `9662251`, `signal_eval.evaluate_weights` giữ nguyên chuỗi `turnover` trước khi `.shift(1)` nên **đã tính đủ** phí ngày đầu mỗi split, ngoại trừ trường hợp `weights` mang vị thế khác `0` ngay từ dòng `0` của `ret` (`se.turnover` dùng `.diff()` nên trả `0` ở dòng `0`). Code cũ của `research_check` luôn cộng trả lại `res.costs["fee"][m].iloc[0]` vào `sharpe_net_engine_adj`, khiến `sharpe_net_engine` (`1.191600`) khớp `signal_eval` nhưng `sharpe_net_engine_adj` (`1.192095`) lại bị lệch giả.
- **Khắc phục:** Căn chuẩn `w_aligned = prepare_targets(weights, ret)` trước khi đối chiếu `se`, và chỉ bù lại phí ngày đầu cho `entry.iloc[0]` khi `first_position == ret.index[0]` và `net.index[0] == ret.index[1]` ([L739-L754](file:///d:/Projects/quant-trading-system/src/backtest/engine.py#L739-L754)).
- **Kết quả sau sửa (dữ liệu thật):** Cả `equal_weight` (`train = 1.191600`, `val = 0.323761`) lẫn `risk_parity` (`train = 1.253421`, `val = 0.270670`) đều cho `sharpe_net_signal_eval == sharpe_net_engine == sharpe_net_engine_adj` với `max_abs_diff <= 4.16e-17`.

### 2.3. `max_drawdown` thiếu mốc vốn gốc `1.0`, tính thiếu sụt giảm ngày đầu cửa sổ
- **Vị trí:** [`tear_sheet`](file:///d:/Projects/quant-trading-system/src/backtest/engine.py#L672-L673) và [`_period_stats`](file:///d:/Projects/quant-trading-system/src/backtest/engine.py#L1028-L1039) (ảnh hưởng tới `yearly_table` và `stress_table`)
- **Nguyên nhân:** Hàm truyền trực tiếp `np.cumprod(1.0 + r)` (không có mốc `1.0` ở đầu) vào `max_drawdown`, làm `running_max` lấy đỉnh ở ngày 0 đã giảm thay vì `1.0`. Trên `stress_table` của `equal_weight`, giai đoạn `2018 Q4 sell-off` từng báo `ret = -16.6113%` nhưng `max_dd = -16.5872%` (`|max_dd| < |ret|`).
- **Khắc phục:** Gắn `[1.0]` vào đầu chuỗi tích luỹ (`np.concatenate(([1.0], np.cumprod(1.0 + r)))`). Sau sửa, `2018 Q4 sell-off` báo nhất quán `ret = -0.166113` và `max_dd = -0.166113`.

### 2.4. `diagnostics["n_rebalances"]` bỏ qua các kỳ tái cân bằng từ `rebalance_every`
- **Vị trí:** [`run_backtest`](file:///d:/Projects/quant-trading-system/src/backtest/engine.py#L472-L476)
- **Nguyên nhân:** `event = moved.any(axis=0)` không gộp `regrid`, nên chạy `equal_weight` với `rebalance_every = 21` thực tế giao dịch ở **88 phiên** nhưng `n_rebalances` lại báo **`1`**.
- **Khắc phục:** Đổi thành `event = moved.any(axis=0) | regrid`, giúp `diagnostics["n_rebalances"]` báo đúng **`88`** phiên.

### 2.5. Lỗ hổng kiểm tra đầu vào & edge-case đã gia cố
1. [`_require_int`](file:///d:/Projects/quant-trading-system/src/backtest/engine.py#L89-L103), [`_require_finite`](file:///d:/Projects/quant-trading-system/src/backtest/engine.py#L106-L128), [`BacktestConfig`](file:///d:/Projects/quant-trading-system/src/backtest/engine.py#L136-L241): chặn `bool`, `NaN`, `±inf` cho toàn bộ tham số số/nguyên (bao gồm `cash_bps`, `vol_min`, `vol_window`, `delay`, `rebalance_every`).
2. [`prepare_targets`](file:///d:/Projects/quant-trading-system/src/backtest/engine.py#L296-L351) & [`run_backtest`](file:///d:/Projects/quant-trading-system/src/backtest/engine.py#L445-L461): chặn `weights` chứa `±inf`, `leverage`/`max_gross` không hợp lệ, `ret` rỗng hoặc chưa sắp xếp tăng dần, và guard `not np.isfinite(net[s]) or 1.0 + net[s] <= 0.0`.
3. [`cost_waterfall`](file:///d:/Projects/quant-trading-system/src/backtest/engine.py#L772-L849): fail-fast nếu `config.capital` được đặt nhưng `adv is None`, đồng thời reset `rebalance_every=None` ở bước `research` cơ sở.
4. [`thin_rebalances`](file:///d:/Projects/quant-trading-system/src/backtest/engine.py#L893-L924): chặn `bool`/số thực cho `k`, `offset` và dùng ngưỡng `TOL` thay vì `ne()` tuyệt đối để bỏ qua nhiễu dấu phẩy động.
5. [`yearly_table`](file:///d:/Projects/quant-trading-system/src/backtest/engine.py#L1042-L1077): xử lý an toàn khi `net` rỗng mà không văng `KeyError: 'n_days'`.
6. [`scale_sleeves`](file:///d:/Projects/quant-trading-system/src/backtest/engine.py#L1201-L1253) & [`combine_sleeves`](file:///d:/Projects/quant-trading-system/src/backtest/engine.py#L1256-L1287): chặn `sleeves` rỗng (tránh `StopIteration`), sắp xếp index của `fractions` trước khi `ffill`, và chặn giá trị `bool` / `NaN` / `±inf`.

---

## 3. Kết quả kiểm định sau chỉnh sửa

- `ruff check src/backtest/engine.py tests/test_engine.py`: **All checks passed!**
- `ruff format --check src/backtest/engine.py tests/test_engine.py`: **2 files already formatted**.
- `pydoclint.main src/backtest/engine.py`: **0 violations** (trước đó: 149 lỗi `ruff` và 24 vi phạm `pydoclint`).
- `.\venv\Scripts\python.exe -m pytest tests/test_engine.py tests/test_portfolio.py tests/test_signal_eval.py tests/test_factor.py tests/test_preprocessing.py -v`: **99 passed in 2.48s** (`10/10` test mới trong [tests/test_engine.py](file:///d:/Projects/quant-trading-system/tests/test_engine.py)).
- [notebooks/backtest.ipynb](file:///d:/Projects/quant-trading-system/notebooks/backtest.ipynb): **31 cells** (`20` markdown, `11` code cells chạy sạch `1..11` không lỗi, `1` biểu đồ PNG, đầy đủ `10` cell phân tích số liệu bằng tiếng Anh, `USE_TEST = False`).

### Điểm kiểm tra logic riêng cho `notebooks/backtest.ipynb`
1. **Không rò rỉ dữ liệu & chốt ngưỡng trước (`USE_TEST = False`):** Nạp đúng [selected.json](file:///d:/Projects/quant-trading-system/data/processed/portfolios/selected.json) (`['equal weight']`), đối chiếu `use_test`, chặn vị thế sau `VAL_END` (`2023-12-31`), cố định toàn bộ tham số `REALISTIC` và ngưỡng kiểm tra (`MAX_RECON_GAP = 1e-12`, `MAX_SHARPE_GAP = 0.20`, `MAX_PART_P95 = 0.05`) trước khi in bảng.
2. **Đối chiếu & kết quả chính trên `equal weight`:**
   - Reconciliation khớp `signal_eval` với sai số tối đa `4.16e-17` (`train` `1.1916`, `val` `0.3238`).
   - Realistic (`$100M`, `delay = 1`, `drift = True`, `rebalance_every = 21`, `Y = 0.5`): `train` Net Sharpe `1.1954` (chi phí `5.92 bps/năm`), `val` Net Sharpe `0.3462` (chi phí `5.00 bps/năm`, `part_p95 = 0.24%` ADV, `unfilled_max = 0.0`), cuối kỳ `3.352x` (`risk parity`: `val` Net Sharpe `0.2792`, `8.00 bps/năm`, cuối kỳ `3.171x`).
   - Thử nghiệm ghép sleeve `pairs` ở Section 8 (chỉ mang tính khám phá, không promote): dùng tỷ lệ vốn cố định (`90/10`, `80/20`) thay vì inverse-vol theo ngày; cả hai mức đều làm giảm `val` Net Sharpe (`0.3462 → 0.3148 → 0.2739` với `scale_sleeves`) và tăng chi phí (`5.0 → 9.3 → 15.7 bps/năm`), khẳng định quyết định giữ `pairs` ngoài danh mục chính là hợp lý.
