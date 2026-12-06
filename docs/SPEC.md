# 规格与数学契约 · `ride_eta_features`

## 1. 数据流与特征维度定义

所有区域实时供需特征向量均采用固定 5 维有序浮点元组 `FEATURE_ORDER`：

| 索引 | 特征名 | 含义 | 物理正常区间 |
|---:|---|---|---|
| 0 | `surge_ratio` | 动态加价倍率 | `[0.5, 6.0]` |
| 1 | `driver_wait_sec` | 司机接单等待时长（秒） | `[0.0, +inf)` |
| 2 | `pickup_eta_sec` | 预计接驾时长 ETA（秒） | `[15.0, 3600.0]` |
| 3 | `supply_demand_gap` | 区域供需缺口比 `(supply - demand) / demand` | 实数 |
| 4 | `cruising_speed_kmh` | 巡游平均车速（km/h） | `[1.5, 130.0]` |

派单特征批中每个请求 `PackedDispatchItem` 的融合特征向量 `fused_feature_vector` 为固定 **18 维**浮点元组：
- `[0..4]`：司机变长轨迹经掩码注意力池化后的 5 维向量 `pooled_trajectory`
- `[5..9]`：起点区域解析特征按锁定区域先验 `(mu, sigma)` 归一化后的 5 维向量
- `[10..14]`：终点区域解析特征按锁定先验归一化后的 5 维向量
- `[15]`：`log1p(max(0, route_detour_km))` 顺路绕行惩罚特征
- `[16]`：起点区域温度缩放校准置信度 `calibrated_confidence`
- `[17]`：OOD 拒识标记 `ood_flag`（`1.0` 表示触发 OOD 拒识回退，`0.0` 表示分布内或常规超时兜底）

## 2. 核心数学公式与数值容限

### 2.1 半开时间窗与防穿越规则（M1）

给定派单请求截断时刻 $t_{\text{cutoff}}$ 与窗长 $W$：
- 有效窗口严格定义为半开区间 $[t_{\text{cutoff}} - W,\, t_{\text{cutoff}})$。
- 未来穿越拦截：任意满足 `event_ts > t_cutoff` 或 `completion_ts > t_cutoff` 的事件立即划归 `FUTURE_LEAK_BLOCKED`，绝不参与聚合，亦不可推动区域水位线。
- 迟到拦截：若区域持久化水位线为 $w_z$ 且宽限期为 $L$，当 `event_ts < w_z - L` 时，事件划归 `LATE_BEYOND_WATERMARK` 并进入隔离表。

### 2.2 空正样本安全评估语义（M2）

对于每个区域桶的二分类标签序列 $y$ 与分数序列 $s$：
- 若总样本数为 0：状态码 `EMPTY_STREAM`，所有指标为 `None`。
- 若正样本数 $P = \sum \mathbb{I}(y_i > 0) = 0$：状态码 `EMPTY_POSITIVE_BUCKET`，`recall = f1 = pr_auc = None`，显式累加 `empty_positive_bucket_count`，禁止以 1.0 朴素准确率掩盖空正样本风险。
- 若 $P > 0$ 且预测正例数为 0：状态码 `NO_RELEVANT_HITS`，`precision = recall = f1 = 0.0`，PR-AUC 仍按完整排序曲线精确计算。

### 2.3 算子世代重叠检测与配置指纹（M3）

- 生效窗声明为半开区间 $[t_{\text{from}}, t_{\text{to}})$，两版本在同 `family` 下发生重叠当且仅当 $t_{\text{from},a} < t_{\text{to},b} \land t_{\text{from},b} < t_{\text{to},a}$。
- 配置指纹：
  $$\text{fingerprint} = \text{SHA256}(\text{canonical\_json}(\text{family}, \text{version\_id}, \text{code\_version}, \text{params}, \text{upstream\_digests}))$$
- 任一参数或上游 DAG 拓扑改变均触发新指纹，并使 `feature_cache_meta` 中旧指纹缓存失效。

### 2.4 Welford 单趟在线均值与方差归一化（M4）

对单维样本序列 $x_1, \dots, x_n$：
$$\mu_k = \mu_{k-1} + \frac{x_k - \mu_{k-1}}{k}, \quad M_{2,k} = M_{2,k-1} + (x_k - \mu_{k-1})(x_k - \mu_k)$$
$$\sigma^2 = \max\left(0,\, \frac{M_{2,n}}{n}\right), \quad s_{\varepsilon} = \sqrt{\sigma^2 + \varepsilon}, \quad z_n = \text{clip}\left(\frac{x_n - \mu_n}{s_{\varepsilon}},\, -c,\, c\right)$$
- 误差保护：$\varepsilon > 0$ 置于根号内部，确保均值高达 $10^5$ 伴微小扰动或零方差常量列时输出与敏感度 $\partial z_n / \partial x_n$ 均严格有限。

### 2.5 三级历史先验兜底、温度校准与 OOD 拒识（M5）

- 先验回退链：`zone_timeslot_prior` → `district_prior` → `city_global_prior`。
- 温度缩放：在验证集 `(raw_logit, label)` 上通过粗网格 + 局部三分搜索最小化二元 NLL，求得最优温度 $T \in [0.25, 8.0]$，降低期望校准误差 ECE。
- OOD 判别：对角 Mahalanobis 距离 $d_M(x) = \sqrt{\frac{1}{5}\sum_{j=1}^5 \left(\frac{x_j - \mu_j}{\max(\sigma_j, 10^{-3})}\right)^2}$，若 $d_M(x) > 4.5$ 或任一物理边界越界，则触发 `ood_rejected = True`、`tier = OOD_REJECTED_FALLBACK`，回退至安全先验并压低校准置信度。

### 2.6 动态 Padding 批不变性（M6）

- 轨迹各步仅使用当前请求所属区域的锁定统计量 $(\mu_{\text{ref}}, \sigma_{\text{ref}})$ 做逐样本归一化。
- 掩码注意力权重仅在 `valid_mask[t] == 1` 位置计算 max-shifted Softmax；Padding 位完全隔离。
- 容限要求：`batch=1` 逐条装配与混长短动态 Padding 拼批的融合特征及打分最大绝对误差 $\le 10^{-6}$（实测 $\le 10^{-9}$）。

## 3. 退化样本原因码清单

| 原因码 | 所属模块 | 触发条件 |
|---|---|---|
| `LATE_GPS_PING` | M1 / M2 | `gps_ping` 事件时间早于 `watermark_ts - allowed_lateness_sec` |
| `EXPIRED_ORDER_BEACON` | M1 / M2 | `order_beacon` 事件时间超过水位线宽限期 |
| `STALE_SUPPLY_HEARTBEAT` | M1 / M2 | `supply_heartbeat` 事件时间超过水位线宽限期 |
| `FUTURE_TIMESTAMP_LEAK` | M1 / M2 | `event_ts > request_cutoff_ts` |
| `FUTURE_COMPLETION_LEAK` | M1 / M2 | `completion_ts > request_cutoff_ts` |
| `OUT_OF_WINDOW_EVENT` | M1 / M2 | `event_ts` 落在半开窗 `[start, end)` 之外（含 `event_ts == end`） |
| `INVALID_TELEMETRY` | M1 / M2 | 特征字段含 `NaN` 或 `Inf` |
| `CONFLICT_BLOCKED` | M3 | 候选版本生效时间窗与同族活跃版本重叠 |
| `EMPTY_POSITIVE_BUCKET` | M2 | 区域评估桶全负样本，避免 0/0 除零 |
| `OOD_MAHALANOBIS_AND_*` | M5 | 实时聚合偏离先验分布且突破路况物理边界，回退历史先验 |
