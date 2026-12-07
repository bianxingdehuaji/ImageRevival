# Task3 结构光显微超分辨率 (SIM) 独立实验数据库 (SQLite3)
# 独立于 Task2 自然图像数据库，专门记录 SIM 多帧光学超分实验配置与宽场/维纳SIM/深度SIM三方对比指标。

from datetime import datetime
from pathlib import Path
import sqlite3

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_DB_PATH = PROJECT_ROOT / "db" / "sim_experiments.db"


def get_sim_connection(db_path: Path = SIM_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.row_factory = sqlite3.Row
    return conn


def init_sim_db(db_path: Path = SIM_DB_PATH) -> None:
    """初始化 SIM 专属的 sim_runs 与 sim_metrics 表。"""
    with get_sim_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sim_runs (
                run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name  TEXT NOT NULL,          -- 如 Wiener_SIM / DFCAN_SIM
                num_frames  INTEGER NOT NULL,       -- 输入原始条纹帧数，标准 2D-SIM 为 9 (3方向 x 3相位)
                scale       INTEGER NOT NULL,       -- 空间超分倍率，衍射极限突破通常为 2x
                epochs      INTEGER NOT NULL,
                lr          REAL NOT NULL,
                best_loss   REAL,
                ckpt_path   TEXT,
                created_at  TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sim_metrics (
                metric_id       INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id          INTEGER NOT NULL,
                sample_name     TEXT NOT NULL,
                widefield_psnr  REAL,               -- 宽场荧光平均图 (2x插值) 基线 PSNR
                wiener_psnr     REAL,               -- 传统频域解调 Wiener-SIM 基线 PSNR
                model_psnr      REAL NOT NULL,      -- 深度学习 SIM 输出 PSNR
                model_ssim      REAL NOT NULL,      -- 深度学习 SIM 输出 SSIM
                model_nrmse     REAL,               -- 显微图像常用归一化均方根误差 (NRMSE，越低越好)
                FOREIGN KEY (run_id) REFERENCES sim_runs(run_id) ON DELETE CASCADE
            );
            """
        )


def log_sim_run(
    model_name: str,
    num_frames: int = 9,
    scale: int = 2,
    epochs: int = 0,
    lr: float = 0.0,
    best_loss: float | None = None,
    ckpt_path: str | None = None,
    db_path: Path = SIM_DB_PATH,
) -> int:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_sim_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO sim_runs (model_name, num_frames, scale, epochs, lr, best_loss, ckpt_path, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (model_name, num_frames, scale, epochs, lr, best_loss, ckpt_path, now),
        )
        return int(cur.lastrowid)


def log_sim_metric(
    run_id: int,
    sample_name: str,
    model_psnr: float,
    model_ssim: float,
    widefield_psnr: float | None = None,
    wiener_psnr: float | None = None,
    model_nrmse: float | None = None,
    db_path: Path = SIM_DB_PATH,
) -> None:
    with get_sim_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO sim_metrics (
                run_id, sample_name, widefield_psnr, wiener_psnr, model_psnr, model_ssim, model_nrmse
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, sample_name, widefield_psnr, wiener_psnr, model_psnr, model_ssim, model_nrmse),
        )


if __name__ == "__main__":
    init_sim_db()
    print(f"SIM 实验数据库已就绪: {SIM_DB_PATH}")
    with get_sim_connection() as conn:
        rows = conn.execute(
            """
            SELECT r.run_id, r.model_name, r.num_frames, r.epochs,
                   COUNT(m.metric_id) AS n_samples,
                   ROUND(AVG(m.widefield_psnr), 2) AS avg_wf_psnr,
                   ROUND(AVG(m.wiener_psnr), 2) AS avg_wiener_psnr,
                   ROUND(AVG(m.model_psnr), 2) AS avg_dl_psnr
            FROM sim_runs r
            LEFT JOIN sim_metrics m ON r.run_id = m.run_id
            GROUP BY r.run_id
            """
        ).fetchall()
        print("当前 SIM 实验记录:", [dict(r) for r in rows])
