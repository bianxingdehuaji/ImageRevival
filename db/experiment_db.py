# ImageRevival 实验记录数据库 (SQLite3)
# 演示如何使用 Python 内置 sqlite3 管理深度学习实验配置 (runs) 与图像评测指标 (metrics)。

from datetime import datetime
from pathlib import Path
import sqlite3

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "db" / "experiments.db"


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")  # 开启外键约束
    conn.row_factory = sqlite3.Row            # 支持按列名读取查询结果
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """初始化 runs（实验记录表）和 metrics（单图评测指标表）。"""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name  TEXT NOT NULL,          -- 模型名称，如 SimpleSRCNN / DnCNN / SRGAN
                task_type   TEXT NOT NULL,          -- 任务类型，如 SR_2x / Denoise_sigma25 / SR_4x
                epochs      INTEGER NOT NULL,       -- 训练轮数
                lr          REAL NOT NULL,          -- 学习率
                best_loss   REAL,                   -- 训练过程最优 Loss
                ckpt_path   TEXT,                   -- 模型权重文件路径
                created_at  TEXT NOT NULL           -- 记录时间
            );

            CREATE TABLE IF NOT EXISTS metrics (
                metric_id     INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id        INTEGER NOT NULL,     -- 外键，关联 runs.run_id
                image_name    TEXT NOT NULL,        -- 测试图片名
                baseline_psnr REAL,                 -- 退化基线 PSNR (dB)
                baseline_ssim REAL,                 -- 退化基线 SSIM
                model_psnr    REAL NOT NULL,        -- 模型输出 PSNR (dB)
                model_ssim    REAL NOT NULL,        -- 模型输出 SSIM
                FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
            );
            """
        )


def log_run(
    model_name: str,
    task_type: str,
    epochs: int,
    lr: float,
    best_loss: float | None = None,
    ckpt_path: str | None = None,
    db_path: Path = DB_PATH,
) -> int:
    """写入一条训练实验记录，返回自动生成的 run_id。"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO runs (model_name, task_type, epochs, lr, best_loss, ckpt_path, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (model_name, task_type, epochs, lr, best_loss, ckpt_path, now),
        )
        return int(cur.lastrowid)


def log_metric(
    run_id: int,
    image_name: str,
    model_psnr: float,
    model_ssim: float,
    baseline_psnr: float | None = None,
    baseline_ssim: float | None = None,
    db_path: Path = DB_PATH,
) -> None:
    """写入某次实验在单张图片上的 PSNR/SSIM 评测结果。"""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO metrics (run_id, image_name, baseline_psnr, baseline_ssim, model_psnr, model_ssim)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (run_id, image_name, baseline_psnr, baseline_ssim, model_psnr, model_ssim),
        )


def seed_sample_data(db_path: Path = DB_PATH) -> None:
    """若数据库为空，将本项目已跑过的真实实验结果导入作为初始数据。"""
    with get_connection(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        if count > 0:
            return

    r1 = log_run("SimpleSRCNN", "SR_2x", 80, 1e-3, 0.000429, "model/simple_srcnn_best.pth", db_path)
    log_metric(r1, "input.png", 31.75, 0.9741, 31.24, 0.9724, db_path)

    r2 = log_run("SimpleSRCNN", "SR_2x", 800, 1e-3, 0.000284, "model/simple_srcnn_best.pth", db_path)
    log_metric(r2, "input.png", 32.97, 0.9781, 31.24, 0.9724, db_path)

    r3 = log_run("DnCNN", "Denoise_sigma25", 100, 1e-3, 0.000423, "model/dncnn_best.pth", db_path)
    log_metric(r3, "input.png", 29.43, 0.7062, 21.99, 0.2027, db_path)
    log_metric(r3, "d9zexji-3e6bc0ed-cf91-4a4c-a24f-bb91cac0b6c7.png", 30.49, 0.5463, 21.99, 0.1513, db_path)

    r4 = log_run("SRGAN", "SR_4x", 40, 1e-4, 0.01003, "model/srgan_generator_best.pth", db_path)
    log_metric(r4, "input.png", 25.26, 0.8168, 25.57, 0.9191, db_path)
    log_metric(r4, "d9zexji-3e6bc0ed-cf91-4a4c-a24f-bb91cac0b6c7.png", 30.51, 0.8897, 31.30, 0.9164, db_path)


def run_demo_queries(db_path: Path = DB_PATH) -> None:
    """运行 3 条经典 SQL 查询示例，展示如何分析实验结果。"""
    with get_connection(db_path) as conn:
        print("=== 1. 查看所有实验记录 (SELECT) ===")
        for row in conn.execute("SELECT run_id, model_name, task_type, epochs, best_loss FROM runs"):
            print(dict(row))

        print("\n=== 2. 联表查询每张图的 PSNR 提升幅度 (JOIN + 计算列) ===")
        sql_join = """
            SELECT r.model_name, r.epochs, m.image_name,
                   m.baseline_psnr, m.model_psnr,
                   ROUND(m.model_psnr - m.baseline_psnr, 2) AS psnr_gain
            FROM runs r
            JOIN metrics m ON r.run_id = m.run_id
            ORDER BY psnr_gain DESC
        """
        for row in conn.execute(sql_join):
            print(dict(row))

        print("\n=== 3. 按模型分组统计平均 PSNR 与最高 PSNR (GROUP BY) ===")
        sql_group = """
            SELECT r.model_name,
                   COUNT(m.metric_id) AS eval_count,
                   ROUND(AVG(m.model_psnr), 2) AS avg_psnr,
                   ROUND(MAX(m.model_psnr), 2) AS max_psnr
            FROM runs r
            JOIN metrics m ON r.run_id = m.run_id
            GROUP BY r.model_name
            ORDER BY avg_psnr DESC
        """
        for row in conn.execute(sql_group):
            print(dict(row))


if __name__ == "__main__":
    init_db()
    seed_sample_data()
    print(f"数据库已就绪: {DB_PATH}\n")
    run_demo_queries()
