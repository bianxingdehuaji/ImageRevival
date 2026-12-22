# Cross-Exam 交叉审查目录 (`exam/`)

用于归档双 Agent 协作（**Builder** 与 **Examiner**）过程中的交接提示词、审查提示词与报告索引。

## 目录结构

```text
exam/
├── README.md                  # 本说明与目录索引
├── prompt/
│   ├── builder/               # Builder 接手、执行与项目迁移 Prompt
│   └── examiner/              # Examiner 独立交叉审查 Prompt
└── report/
    ├── builder/               # Builder 侧交接清单、协议与勘误索引
    └── examiner/              # Examiner 独立交叉审查报告索引
```

## 分工说明

- **Builder**（实现与执行方）：负责实验协议、代码实现、训练/评测、交接清单与勘误记录。
- **Examiner**（独立审查方）：默认只读数据库与权重，独立复算指标、核查公平性与统计口径，出具独立交叉审查报告与停止/放行裁决。

## 规范约定

- 新的 Builder / Examiner Prompt 直接保存在 `exam/prompt/{builder,examiner}/` 下，不再散落于仓库根目录。
- 正式研究日志与历史审查报告按 `AGENTS.md` 第 8 节保留在 `log/YYYY-MM-DD_TaskN_topic.md`，本目录 `exam/report/{builder,examiner}/` 负责维护按角色分类的索引入口。
