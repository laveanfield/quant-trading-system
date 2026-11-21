# Code & Logic Review: `notebooks/alpha.ipynb` và các hàm liên quan

**Phạm vi kiểm tra:**
- [alpha.ipynb](file:///d:/Projects/quant-trading-system/notebooks/alpha.ipynb) (toàn bộ 9 section: kiểm tra volume/split, xây dựng feature & label, purge gap, future cut, shuffled labels, horizon scan, grid search WF, OOS AUC/IC, permutation importance, portfolio evaluation & sensitivity)
- [src/strategies/alpha.py](file:///d:/Projects/quant-trading-system/src/strategies/alpha.py) (`FeatureBuilder`, `LabelBuilder`, `WalkForwardCV`, `walk_forward_predict`, `grid_search_wf`, `horizon_scan`, `oos_permutation_importance`, `scores_to_panel`, `build_ml_dataset`)
- [src/evaluation/signal_eval.py](file:///d:/Projects/quant-trading-system/src/evaluation/signal_eval.py) (`long_short_weights`, `portfolio_returns`, `turnover`, `net_returns`, `sharpe_ci`, `capm_alpha`, `evaluate_signal`, `compare_signals`, `random_scores`)

---

## 1. Tổng quan đánh giá

Pipeline ML trong `alpha.ipynb` và `alpha.py` / `signal_eval.py` được thiết kế rất chặt chẽ về mặt chống rò rỉ dữ liệu (leakage discipline):
- **Tách pha rõ ràng:** Tune hoàn toàn trên `PHASES["tune"]` (`<= TRAIN_END`), đánh giá trên `PHASES["val"]`, khóa test khi `USE_TEST = False`.
- **Chống rò rỉ nhãn & feature:**
  - `FeatureBuilder` chuẩn hóa theo từng cổ phiếu bằng `RobustRollingScaler(..., shift=True)` (loại bỏ self-suppression) và đã sửa lỗi `.sort_index()` trong `_factor_scores`.
  - `WalkForwardCV` ép `purge >= labels.attrs["horizon"]` (`_check_purge`) để nhãn training `[t+1, t+h]` không chạm vào block validation.
  - `walk_forward_predict` chấm điểm **tất cả** các dòng hợp lệ trong ngày validation (kể cả 60% ở giữa không có nhãn) để tránh look-ahead khi đưa vào backtest danh mục.
- **Kiểm chứng thực nghiệm đầy đủ:** Section 2 chạy đủ 3 lớp kiểm tra (purge gap, future cut + control feature, shuffled labels AUC = 0.498).
- **So sánh công bằng:** ML, `factor composite`, và `RANDOM` cùng đi qua `signal_eval.compare_signals` với cùng tập ngày có điểm (`ref.notna()`), cùng trễ giao dịch `shift(1)` và cùng chi phí `cost_bps`.

Khi rà soát chi tiết các edge-case trong `src/strategies/alpha.py`, có **3 điểm bảo vệ số học / edge-case** cần bổ sung để tránh phát sinh `±inf` hoặc nhãn sai ở dữ liệu biên.

---

## 2. Các lỗi logic / edge-case đã phát hiện và đã sửa

### 2.1. Sinh `-inf` / `+inf` trong `FeatureBuilder._volume_features` khi khối lượng bằng `0` hoặc không đổi
- **Vị trí:** [`FeatureBuilder._volume_features`](file:///d:/Projects/quant-trading-system/src/strategies/alpha.py#L536-L553)
- **Nguyên nhân:**
  - Trong `vol_trend_{w_name}`: chia cho `roll.std()` không guard `std > 0`, nếu khối lượng không đổi trong cửa sổ sẽ sinh `inf`.
  - Trong `vol_ratio_5_63` và `pv_divergence`: `v_ma63` đã thay `0` bằng `NaN`, nhưng `v_ma5` chưa thay `0` bằng `NaN`. Nếu một cổ phiếu có 5 ngày liên tiếp `volume == 0`, `np.log(0 / v_ma63)` tạo ra **`-inf`**, kéo theo `pv_divergence = mom_5 * (-inf)` tạo `±inf` hoặc `NaN`.
- **Khắc phục:** Guard `std.where(std > 0)` và `v_ma5 = v.rolling(5, min_periods=5).mean().replace(0, np.nan)`, đồng thời dùng lại `feats["vol_ratio_5_63"]` cho `pv_divergence`.

### 2.2. Chia cho `0` trong `FeatureBuilder._technical` (`macd_{fast}_{slow}`)
- **Vị trí:** [`FeatureBuilder._technical`](file:///d:/Projects/quant-trading-system/src/strategies/alpha.py#L389-L393)
- **Nguyên nhân:** `(ema_fast - ema_slow) / p` không guard `p == 0`.
- **Khắc phục:** Chia cho `p.replace(0, np.nan)`.

### 2.3. Edge-case `n_valid == 1` trong `LabelBuilder.build(..., mode="cross_sectional")`
- **Vị trí:** [`LabelBuilder.build`](file:///d:/Projects/quant-trading-system/src/strategies/alpha.py#L765-L772)
- **Nguyên nhân:** Tương tự `diagnostics.make_forward_labels`, nếu một ngày chỉ có 1 mã hợp lệ (`n_valid == 1`), `k = 1` nên mã duy nhất vừa thỏa `ranks <= 1` (`0.0`) vừa bị ghi đè bởi `ranks > 0` (`1.0`).
- **Khắc phục:** Thêm `labels = labels.where(n_valid >= 2, axis=0)`.

---

## 3. Các điểm lưu ý trong `signal_eval.py` và `alpha.ipynb` (không phải lỗi)

1. **`_hold_between_rebalances` với `rebalance > 1`:**
   - Lịch rebalance lấy theo `np.arange(len(weights)) % rebalance == 0` trên toàn index của panel. Trong `alpha.ipynb`, cả `ML`, `factor composite` và `RANDOM` đều dùng chung mask `ref.notna()` nên ngày bắt đầu và ngày rebalance hoàn toàn đồng bộ.
2. **`n_unscored` tăng ở 2 fold cuối của `val` (Section 5):**
   - Như notebook đã ghi nhận (627 và 933 dòng ở 2 fold cuối), nguyên nhân có thể đến từ `NaN` của một số feature hoặc `MAD == 0` trong cửa sổ 252 ngày của `RobustRollingScaler`. Điều này được ghi nhận minh bạch trong bảng fold.
3. **Diễn giải kết quả nghiên cứu (Section 9):**
   - Kết luận của notebook là hoàn toàn trung thực và nhất quán với số liệu: trên tập 110 feature này, cả Logistic Regression (val AUC `0.4760`, net Sharpe `-0.326`) lẫn XGBoost (val AUC `0.4950`, net Sharpe `-0.669`) đều không tạo ra tín hiệu vượt `RANDOM` hay `factor composite`, nên giữ nguyên `USE_TEST = False` là đúng quy trình.
