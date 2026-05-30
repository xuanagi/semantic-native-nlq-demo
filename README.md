# 语义原生智能问数开源参考实现

用亚马逊选品和竞品评论这个具体业务场景，做一个**语义原生智能问数**的开源参考实现。

> 将业务对象、指标口径、查询边界和证据链，沉淀成一套统一语义，让人类问数、Agent 调用、Dashboard 展示和后续 ML Pipeline 共同复用。

系列文章入口：

- https://ai.agentstack.space/ask-data/overview.html

## 项目目标

- 智能问数不应该只理解成一个聊天入口，而应该是统一业务语义的第一个消费入口。
- 后续要把系统继续扩展到 Agent、Dashboard 和 ML Pipeline，不应该让每个入口各写一套查询逻辑。

## 当前主线

项目整体架构分成六层：

```text
公开数据 / 用户导入数据
        ↓
数据清洗与标准化
        ↓
数据仓库层：商品、评论、评论洞察、商品日指标
        ↓
Cube 语义层：指标、维度、口径、关系
        ↓
智能问数层：自然语言 → 受控 IR（当前实现为 Cube Query）→ 答案生成
        ↓
Agent / Dashboard / ML Pipeline
```

## 项目截图

### 问数首页

![问数首页](./images/nlq-home.png)

### 受控 IR / Cube Query 返回

![受控 IR](./images/nlq-controlled-ir.png)

### Cube 配置总览

![Cube 配置总览](./images/cube-config-overview.png)

## 快速开始

当前默认基于 `Amazon Reviews 2023` 的 `All Beauty` 子集。启动后可先访问 `/`、`/dashboard` 和 `/cube-config` 查看效果。

1. 安装依赖

```bash
python -m pip install -r requirements.txt
```

2. 启动本地 `Postgres` 和 `Cube`

```bash
docker compose up -d postgres cube
```

3. 导出原始 `Parquet`

```bash
python -m warehouse.ingest.export_parquet
```

4. 装载 `Postgres` 并构建 marts

```bash
python -m warehouse.ingest.load_postgres
```

5. 构建评论洞察

```bash
python warehouse/ingest/build_review_insights.py
```

6. 启动本地 API

```bash
uvicorn services.nlq_api.main:app --reload --port 18110
```

7. 运行 smoke checks

```bash
python scripts/run_smoke_checks.py
```
