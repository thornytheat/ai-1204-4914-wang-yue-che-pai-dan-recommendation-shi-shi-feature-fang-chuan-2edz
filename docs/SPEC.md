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

### 2.7 相邻两批司机名额仲裁与名单冻结（M8）

失败批次重跑不得新增名额、已下发名单不可改，均落为可审计不变量，定义在 `dispatch_roster_arbiter`：

- **单司机单名额**：任意时刻每个 `driver_id` 至多归属一个持有批；同一批内重复 `driver_id` 只保留首个 claim，其余记 `DUPLICATE_DRIVER_WITHIN_BATCH`；已下发名单中每个司机恰好出现一次。
- **批次状态与名额**：
  - `PENDING`：已提交、尚未开始下发。
  - `IN_FLIGHT`：名单已在下发、回执未到。
  - `CONFIRMED`：收到回执。
  - `PUBLISHED`：名单已冻结。
  - `FAILED` / `WITHDRAWN`：已释放全部本批名额。
  - 前四态可持有名额；后两态不持有任何名额，但 `claims` 仍保留，便于重跑复核原始额度。
- **释放只收自己的名额**：`fail`/`withdraw` 仅删除 `owner == 本批` 的条目；其他批仍在占用的司机不受影响。释放后按仲裁规则在等待队列中晋升，晋升结果以 `PROMOTED_AFTER_OWNER_RELEASE` 标注。
- **重跑不新增名额**：`FAILED`/`WITHDRAWN` 批可重提，但提交集合必须是原始司机集合的子集；出现任何新司机则整单拒绝（`RETRY_NEW_DRIVER_BLOCKED`），不分配任何名额。持有态的重复提交也不得扩集（`DRIVER_SET_FROZEN`）。
- **按实际状态裁决归属**：归属不由“谁先调用”决定，而由两批实际状态与状态进入次序决定：
  - 当前持有批为 `IN_FLIGHT` / `CONFIRMED` / `PUBLISHED`（已承诺）时不可被抢占。新批此时只能等待：
    - 抢占批同处 `IN_FLIGHT`：先进入下发者保留司机，后者记 `PREEMPTED_BY_ACTIVE_PEER`（必须撤回，避免双归属）；
    - 新批为 `PENDING`：记 `WAITING_FOR_PEER_ACK`（等旧批回执或释放）。
  - 当前持有批仍为 `PENDING`（尚未下发任何数据）时，正在下发的批可直接改派：胜者记 `REASSIGNED_OVER_PENDING`。这是唯一允许“直接改派”的情形。
  - 双方均 `PENDING` 时按提交序（`submission_seq`）决出，后者记 `WAITING_FOR_PEER_RELEASE`。
  - **归属粘性**：名额一旦判给某批，只有当前持有批自身状态变化（释放，或其 `PENDING` 态被下发方抢占）才会转移；败方随后推进自身状态不会夺回名额，杜绝“归属来回翻转”与“同一司机两个归属”。
- **已下发名单不可变**：`publish` 产出 `PublishedRoster` 快照（`roster_id`、递增 `version`、内容 SHA-256 `checksum`）。发布后该批任何 `retry`/`fail`/`withdraw` 均被拒绝（`PUBLISHED_ROSTER_IMMUTABLE`），重复 `publish` 原样返回同一快照；后续别批失败也不会改动快照内容。省略 `batch_id` 发布时冻结当前整份可派计划（跨两批每司机一行）。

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
| `DUPLICATE_DRIVER_WITHIN_BATCH` | M8 | 同一批次内重复提交同一司机，仅首个 claim 计名额 |
| `RETRY_NEW_DRIVER_BLOCKED` | M8 | 失败/撤回批重跑引入原始额度外的司机，整单拒绝 |
| `PREEMPTED_BY_ACTIVE_PEER` | M8 | 两批均已下发且选中同一司机，后下发批必须撤回 |
| `WAITING_FOR_PEER_ACK` / `WAITING_FOR_PEER_RELEASE` | M8 | 司机被先批占用（分别处于下发中 / 仅提交），新批等待 |
| `BLOCKED_BY_COMMITTED_OWNER` / `BLOCKED_BY_PUBLISHED_ROSTER` | M8 | 司机归属已确认批次 / 已下发名单，不可抢占 |
| `REASSIGNED_OVER_PENDING` | M8 | 原持有批尚未下发，正在下发的批直接改派成功 |
