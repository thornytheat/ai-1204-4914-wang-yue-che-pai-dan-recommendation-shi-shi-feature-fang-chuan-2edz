> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# ride_eta_features · 网约车派单推荐实时特征防穿越与超时兜底

基于 Python 3.11 纯标准库实现的网约车派单推荐实时特征流水线，覆盖事件时间水位线推进、半开时间窗防穿越过滤、迟到埋点隔离与空正样本安全评估、实时算子世代版本路由与指纹缓存失效、Welford 数值稳定滚动供需编码、三级区域历史先验兜底与温度校准 OOD 拒识、批不变动态 Padding 派单特征批装配以及 SQLite WAL 血缘台账原子导出。

## 架构概览

项目采用 8 个物理隔离的领域子包（严格无环 DAG，跨模块仅经 `contracts.py` / `service.py` 公开契约通信）与独立 SQLite WAL 持久层：

1. `trip_watermark_gate`：单调区域水位线推进、半开时间窗 `[t_start, t_end)` 归属校验与未来时间戳/未来完单穿越拦截。
2. `delayed_ping_isolator`：迟到 GPS/订单埋点 SQLite WAL 幂等隔离登记、原因码归因与空正样本安全统计（F1 / PR-AUC）。
3. `transform_ver_router`：特征算子世代 `[effective_from, effective_to)` 生效窗重叠拦截、DAG 环检测与 SHA-256 配置指纹缓存失效。
4. `rolling_supply_encoder`：区域滚动供需 Welford 单趟在线均值/方差归一化（防 `1e5+eps` 抵消与零方差除零）与指纹绑定缓存。
5. `zone_prior_backfill`：超时/稀疏区域三级历史先验兜底（区域时段 → 行政区 → 城市全局）、温度缩放置信校准与 Mahalanobis + 物理边界 OOD 拒识。
6. `dispatch_batch_packer`：变长司机行程轨迹动态 Padding 拼批与严格 `batch=1` 批不变掩码注意力池化。
7. `dispatch_roster_arbiter`：相邻两批（可同时提交）的司机名额仲裁——同一司机最多占一个可派名额、失败/撤回只收回本批名额、失败批重跑不得新增名额、按两批实际状态裁决归属，并把已下发名单冻结为不可变快照。
8. `ride_feature_lineage`：跨模块事件守恒对账（`ingested = valid_encoded + quarantined_late + future_blocked + out_of_window`）、SQLite WAL 台账落盘与原子 JSON 清单导出。

## 快速运行（零第三方依赖）

### 1. 运行单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. 运行 CLI

```bash
# 正常派单特征流演示
PYTHONPATH=src python3 -m ride_eta_features.cli demo

# 退化压力流演示（迟到埋点、未来完单穿越、版本冲突、1e5 大偏移常量方差、OOD 路况拒识、超时兜底与批不变校验）
PYTHONPATH=src python3 -m ride_eta_features.cli degraded

# 单独运行水位线闸门 / 拼批 / 相邻两批司机名额仲裁 / 血缘查询
PYTHONPATH=src python3 -m ride_eta_features.cli --db /tmp/ride_eta.sqlite3 watermark
PYTHONPATH=src python3 -m ride_eta_features.cli --db /tmp/ride_eta.sqlite3 pack
PYTHONPATH=src python3 -m ride_eta_features.cli --db /tmp/ride_eta.sqlite3 roster
PYTHONPATH=src python3 -m ride_eta_features.cli --db /tmp/ride_eta.sqlite3 lineage
```

### 3. 启动 HTTP API 服务

```bash
PYTHONPATH=src RIDE_FEATURES_PORT=8000 python3 -m ride_eta_features.api
```

或使用 Docker Compose（宿主端口 `18214` 映射到容器端口 `8000`）：

```bash
docker compose up --build
curl http://127.0.0.1:18214/healthz
curl http://127.0.0.1:18214/routes
curl -X POST http://127.0.0.1:18214/api/pipeline/run \
  -H 'Content-Type: application/json' \
  -d '{"mode": "degraded"}'
```

## 文档

- [系统规格与数学契约](docs/SPEC.md)
- `docs/ARCHITECTURE.md`：子系统边界、关键工程约束与回归测试索引。
