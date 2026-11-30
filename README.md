# MiniHybridDB V1.1

一个可以断网运行的单进程混合检索引擎。核心用 Python 和 NumPy 实现，提供嵌入式接口和 FastAPI 服务。

```text
Python / FastAPI → HybridEngine (RWLock)
                     ├─ 写入 → WAL + fsync → 文档表 / HNSW / BM25
                     ├─ 查询 → 元数据过滤 → 双路排名 → RRF → Top K
                     └─ 恢复 ← Snapshot + 增量 WAL
```

- **HNSW** 使用随机分层、上层贪心导航和双堆候选搜索。余弦向量预归一化，L2 分数取欧氏距离的负值。更新和删除保留旧节点供导航。
- **BM25** 维护倒排表与文档长度，英文按词切分，中文同时索引单字和相邻双字。缺少输入向量时，对词和字符 n-gram 做确定性哈希嵌入。
- **RRF** 按两路排名加权融合，支持元数据等值、范围和集合过滤。结果携带原始分数。
- **持久化与并发** 写入先同步 CRC32 日志，快照经临时文件原子替换后轮转日志。启动时修复损坏的日志尾记录。RWLock 允许并发读并优先调度等待写者。同一数据目录使用一个服务进程，只加载可信目录中的 pickle 快照。首次快照前重启须使用相同的维度、度量及种子。

## 快速开始

在 Windows PowerShell 中，已有虚拟环境可以直接运行后三条命令。安装到其他离线环境时，可用本地 wheel 目录通过 pip 的 `--no-index --find-links` 提供依赖和构建工具。

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m uvicorn minihybriddb.server:app
.\.venv\Scripts\python.exe -m minihybriddb.bench --n 2000 --dim 64 --queries 100
```

服务默认写入当前目录下的 `data/`。向 `POST /upsert` 提交 `{"doc_id":"db1","text":"数据库索引","metadata":{"year":2024}}`，再向 `POST /search` 提交 `{"query_text":"索引","filters":{"year":{"$gte":2024}}}`。可在本机 `/docs` 查看完整请求模型。

- `POST /upsert/batch`: `{"documents":[{"doc_id":"db1","text":"index"}]}` -> `{"upserted":1}`. WAL records share one fsync; an interrupted batch may replay a complete prefix.
- `POST /compact` (no body): rebuilds the active graph under the write lock, snapshots it and truncates the WAL. Example: `{"reclaimed_tombstones":3,"active_vectors":10}`.

## 实测基准

2,000 个归一化随机向量，维度 64，100 个独立查询，cosine，seed 42。逐查询对比 NumPy 精确扫描，计时包含各检索函数的调用开销。此规模下连续数组扫描更快。

| Metric | Value |
|---|---:|
| Build (s) | 3.444 |
| Build (vectors/s) | 580.8 |
| Recall@10 | 0.974 |
| HNSW QPS | 976.1 |
| HNSW Mean (ms) | 1.0245 |
| HNSW P50 (ms) | 0.9131 |
| HNSW P95 (ms) | 1.7149 |
| HNSW P99 (ms) | 2.5235 |
| Brute-force QPS | 37181.6 |
| Brute-force Mean (ms) | 0.0269 |
| Brute-force P50 (ms) | 0.0239 |
| Brute-force P95 (ms) | 0.0460 |
| Brute-force P99 (ms) | 0.0610 |
| Speedup | 0.0263x |
