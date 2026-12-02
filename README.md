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

在项目虚拟环境中运行：

```shell
python -m minihybriddb.bench --sweep 16 32 64 128
```

Windows，Core i7-13700H，Python 3.14.6，NumPy 2.5.2。2,000 个 64 维归一化随机向量，100 个独立查询，cosine，seed 42。共用一张 HNSW 图（M=16，efConstruction=200）。每组先预热 10 次，再串行计时 100 次。QPS 为查询数除以检索总耗时。

| 方法 | efSearch | Recall@10 | QPS | P50 (ms) | P95 (ms) |
|---|---:|---:|---:|---:|---:|
| Brute-force | — | 1.000 | 33533.4 | 0.0285 | 0.0377 |
| HNSW | 16 | 0.703 | 2075.2 | 0.4065 | 0.7892 |
| HNSW | 32 | 0.882 | 1346.1 | 0.6312 | 1.4805 |
| HNSW | 64 | 0.974 | 840.0 | 1.1236 | 1.7582 |
| HNSW | 128 | 0.997 | 416.7 | 2.1892 | 4.3353 |
| Hybrid | 64 | — | 664.2 | 1.3005 | 2.7778 |

Recall@10 为向量检索与 NumPy 精确 Top 10 的平均重合比例。Hybrid 调用内存引擎，输入预生成向量和两个合成关键词（40 个主题、127 个标签），HNSW 与 BM25 各取 32 个候选，RRF 等权融合后返回 10 条。Hybrid 行仅评估检索性能，可用 `--ef-search` 调整其搜索宽度。
