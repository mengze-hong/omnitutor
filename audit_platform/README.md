# OmniTutor 独立人工质检与裁判复核平台

单页轻量标注与评测平台（Python `aiohttp` + SQLite WAL + JSONL 双写日志），支持：

1. **① 全量盲测与独立标注（352 条，单遍两阶段）**
   - **第一步（因果真人助教盲测）**：隐藏总时长与进度条、强制 1× 实时播放，按 `Space` 锁定介入时刻或播完选“全程安静”。
   - **第二步（独立标注与全量质检）**：第一步提交后，同一页下方立即自动展开第二步标注区并解锁进度条，可回看核对并按 `0–5` 独立选择场景（`N0–N5`）。时间字段由所选场景决定。可逐项点击“填入当前秒”，也可按 `T` 填第一项，按 `Shift+T` 填 N2 的第二项。评清晰度后按 `Ctrl/Cmd+Enter` 保存并切下一条。
2. **② 裁判与“抠得过细”核查（80 条）**：隐藏模型名和自动裁判分数，结合原视频和参考答案核查三项质量与杠精挑刺现象。
3. **③ 后台统计 & 分歧仲裁（管理员可见）**：配置 `OMNITUTOR_AUDIT_ADMIN_CODE` 后，用 `?admin=你的管理员口令` 进入后台，可查看分类一致率、分事件时间偏差、真人基线指标并导出 JSON / CSV。

## 快速启动

```bash
pip install aiohttp

# 1. 将转码后的 352 条 H.264/AAC 视频放到 media_cache/ 目录
#    （若有原始数据集视频，可用 transcode_all352.py 批量转码）

# 2. 本地启动（默认监听 127.0.0.1:18830；本机直连免口令）
python3 audit_server.py --host 127.0.0.1 --port 18830

# 如需公网部署并开启访问口令：
OMNITUTOR_ACCESS_CODE=标注访问口令 \
  OMNITUTOR_AUDIT_JUDGE_CODE=裁判访问口令 \
  OMNITUTOR_AUDIT_ADMIN_CODE=管理员口令 \
  python3 audit_server.py --host 0.0.0.0 --port 18830
```

独立标注和裁判复核共享 71 个录屏。裁判复核员在单独的浏览器会话中打开 `?judge=1` 并输入裁判访问口令，使用原有复核表单。管理员也可以访问复核页。裁判、管理员口令只分发给对应角色，且均须与独立标注口令不同。未配置裁判口令时，复核页仅管理员可用。管理员口令无默认值。盲测期间仅向标注员分发标注入口，原始清单和裁判资料限对应角色访问。

## 目录说明

- `audit_server.py`：后端服务（SQLite 自动初始化于 `data/audit.db`，每次提交同时追加到 `data/*.jsonl`）
- `public/index.html`：单页前端（已合并第一步盲测与第二步独立标注）
- `data/iaa_items.json`：352 条全量盲测与独立标注清单。服务端读取 `gold`，其中包含交互类型、事件时间与参考答案。
- `data/judge_items.json`：80 条裁判复核清单（含参考答案与匿名回复）
- `transcode_all352.py`：将原视频转码为浏览器兼容 H.264/AAC 的脚本

## 时间标注与导出

| 独立选择 | SQLite、JSON 与 CSV 字段 | 原标注字段 |
| --- | --- | --- |
| N0、N4 | 无 | 无 |
| N1 | `error_step_finished_s` | `error_step_finished` |
| N2 | `error_step_finished_s`、`self_correction_onset_s` | `error_step_finished`、`t_f` |
| N3、N5 | `question_completion_s` | `t_q` |

`public/index.html` 中的 `selectIaaRegime`、`stampIaaTime` 和 `submitIaa` 管理字段、抓时和保存。切换场景会清空本次未保存的时间字段。 `audit_server.py` 中的 `handle_submit_iaa` 按独立所选类型验证字段，接受闭区间 `[0, duration_s]` 内的时间，且要求 N2 的自纠开始时间大于等于错误步骤完成时间。原标注保留 `t_s` 和 `question_start_t_q`，供原有真人基线评分使用。

`init_db` 启动时为 SQLite 表追加三个可空时间列和 `temporal_schema_version`。旧记录为版本 1，保留原 `key_time_s`、完成状态和日志。旧时间点不会填入任何事件字段。参与者主动重标保存后，版本变为 2，命名字段可用于比较，原通用时间点仍保留。新标注与追加的 JSONL 条目使用版本 2。不适用的字段在数据库和 JSON 导出中为 `null`，CSV 中为空。旧版浏览器页面需刷新后继续提交。

`build_metrics_report` 读取当前 SQLite 记录并实时计算指标。完整 JSON 导出与统计 API 包含双人及对原标注的分类指标与分事件指标，IAA CSV 包含原始标注行。原先的汇总时间误差字段由 `temporal.measures` 中的分事件指标取代。六分类与开口/安静二分类沿用原先的统计口径。时间统计按同型同事件计算绝对偏差，报告有效样本数、平均值、中位数以及偏差不超过 1 秒、2 秒的比例。N2 延迟偏差取双方各自的「自纠开始 − 错误步骤完成」之差的绝对值。

- 每组对照报告总条数、类型不一致的条数及含旧记录的条数。对原标注的统计另报找不到对应原标注条目的数量。
- 每项指标的总对照数由同型适用、类型不一致但至少一方适用、双方都不适用三个计数构成。即使两种类型都要求同一事件，类型不一致的条目也计入该事件的类型不一致数。
- 同型适用数由有效、旧版、缺值、无效四个互斥计数构成。按旧版、缺值、无效的顺序归类。单个事件与 N2 延迟分别判定缺值和有效性。无有效样本时，偏差和比例为 `null`。
- 原有三档质检类别保留。录屏或题干瑕疵分布按是否选择 `defective` 汇总。边界清晰度使用 `clear` 和 `borderline`，将瑕疵类别计为边界未评。该表单只有一道复合质检题，因此瑕疵统计反映报告情况。

可用 `python3 -B -m unittest discover -s tests -v` 运行回归测试。测试使用临时 SQLite 数据库和本地 HTTP 服务。
