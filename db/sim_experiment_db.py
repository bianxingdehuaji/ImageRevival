# Task3 / Task4 结构光显微超分辨率 (SIM) 独立实验数据库 (SQLite3)
# 独立于 Task2 自然图像数据库，记录 SIM 多帧光学超分实验配置、物理约束权重、多测试集切片以及 PSNR/SSIM/NRMSE/FWHM/RSE 指标。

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


def _ensure_column(conn: sqlite3.Connection, table: str, col_name: str, col_def: str) -> None:
    """幂等向后兼容迁移：若旧表中缺少指定列，则通过 ALTER TABLE 自动补齐。"""
    existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table});").fetchall()}
    if col_name not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def};")


def init_sim_db(db_path: Path = SIM_DB_PATH) -> None:
    """初始化并幂等升级 SIM 专属的 sim_runs 与 sim_metrics 表（兼容 Task3 & Task4）。"""
    with get_sim_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sim_runs (
                run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name  TEXT NOT NULL,          -- 如 Wiener_SIM / DFCAN_SIM / PI-sLSSIM-RCAN
                num_frames  INTEGER NOT NULL,       -- 输入原始条纹帧数，标准 2D-SIM 为 9 (3方向 x 3相位)
                scale       INTEGER NOT NULL,       -- 空间超分倍率 (DFCAN=2x, sLSSIM=1x)
                epochs      INTEGER NOT NULL,
                lr          REAL NOT NULL,
                best_loss   REAL,
                ckpt_path   TEXT,
                created_at  TEXT NOT NULL,
                task_tag    TEXT DEFAULT 'Task3',   -- 任务归属标识 (Task3 / Task4)
                loss_config TEXT DEFAULT ''         -- 损失配置与输入模式摘要
            );

            CREATE TABLE IF NOT EXISTS sim_metrics (
                metric_id       INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id          INTEGER NOT NULL,
                sample_name     TEXT NOT NULL,
                widefield_psnr  REAL,               -- 宽场/等效共聚焦平均图基线 PSNR
                wiener_psnr     REAL,               -- 传统频域解调 Wiener-SIM 基线 PSNR
                model_psnr      REAL NOT NULL,      -- 深度学习 SIM 输出 PSNR
                model_ssim      REAL NOT NULL,      -- 深度学习 SIM 输出 SSIM
                model_nrmse     REAL,               -- 归一化均方根误差 (NRMSE，越低越好)
                eval_split      TEXT DEFAULT 'val', -- 验证集切片标识 (val / snr_low / snr_very_low / mie_scattering)
                model_fwhm_px   REAL,               -- 模型重建亚衍射单丝中位 FWHM (像素)
                gt_fwhm_px      REAL,               -- GT 对应位置亚衍射单丝中位 FWHM (像素)
                squirrel_rse    REAL,               -- 无真值 PSF 回卷一致性残差误差 (SQUIRREL-RSE，越低越好)
                fg_aleau        REAL,               -- 前景像素平均偶然不确定度 (FG-AleaU)
                fg_episu        REAL,               -- 前景像素平均认知不确定度 (FG-EpisU)
                calib_mae       REAL,               -- 预测概率分布校准绝对误差 (Calib-MAE)
                FOREIGN KEY (run_id) REFERENCES sim_runs(run_id) ON DELETE CASCADE
            );
            """
        )
        # 对已存在的历史 Task3/Task4 数据库执行无损列迁移
        _ensure_column(conn, "sim_runs", "task_tag", "TEXT DEFAULT 'Task3'")
        _ensure_column(conn, "sim_runs", "loss_config", "TEXT DEFAULT ''")
        _ensure_column(conn, "sim_metrics", "eval_split", "TEXT DEFAULT 'val'")
        _ensure_column(conn, "sim_metrics", "model_fwhm_px", "REAL")
        _ensure_column(conn, "sim_metrics", "gt_fwhm_px", "REAL")
        _ensure_column(conn, "sim_metrics", "squirrel_rse", "REAL")
        _ensure_column(conn, "sim_metrics", "fg_aleau", "REAL")
        _ensure_column(conn, "sim_metrics", "fg_episu", "REAL")
        _ensure_column(conn, "sim_metrics", "calib_mae", "REAL")


def log_sim_run(
    model_name: str,
    num_frames: int = 9,
    scale: int = 2,
    epochs: int = 0,
    lr: float = 0.0,
    best_loss: float | None = None,
    ckpt_path: str | None = None,
    task_tag: str = "Task3",
    loss_config: str = "",
    db_path: Path = SIM_DB_PATH,
) -> int:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_sim_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO sim_runs (
                model_name, num_frames, scale, epochs, lr, best_loss, ckpt_path, created_at, task_tag, loss_config
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (model_name, num_frames, scale, epochs, lr, best_loss, ckpt_path, now, task_tag, loss_config),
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
    eval_split: str = "val",
    model_fwhm_px: float | None = None,
    gt_fwhm_px: float | None = None,
    squirrel_rse: float | None = None,
    fg_aleau: float | None = None,
    fg_episu: float | None = None,
    calib_mae: float | None = None,
    db_path: Path = SIM_DB_PATH,
) -> None:
    with get_sim_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO sim_metrics (
                run_id, sample_name, widefield_psnr, wiener_psnr, model_psnr, model_ssim, model_nrmse,
                eval_split, model_fwhm_px, gt_fwhm_px, squirrel_rse, fg_aleau, fg_episu, calib_mae
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                sample_name,
                widefield_psnr,
                wiener_psnr,
                model_psnr,
                model_ssim,
                model_nrmse,
                eval_split,
                model_fwhm_px,
                gt_fwhm_px,
                squirrel_rse,
                fg_aleau,
                fg_episu,
                calib_mae,
            ),
        )


if __name__ == "__main__":
    init_sim_db()
    print(f"SIM 实验数据库已就绪: {SIM_DB_PATH}")
    with get_sim_connection() as conn:
        rows = conn.execute(
            """
            SELECT r.run_id,
                   COALESCE(r.task_tag, 'Task3') AS task_tag,
                   r.model_name,
                   r.epochs,
                   COALESCE(m.eval_split, 'val') AS eval_split,
                   COUNT(m.metric_id) AS n_samples,
                   ROUND(AVG(m.widefield_psnr), 2) AS avg_wf_psnr,
                   ROUND(AVG(m.model_psnr), 2) AS avg_dl_psnr,
                   ROUND(AVG(m.model_ssim), 4) AS avg_dl_ssim,
                   ROUND(AVG(m.model_fwhm_px), 2) AS avg_fwhm_px,
                   ROUND(AVG(m.squirrel_rse), 4) AS avg_rse,
                   ROUND(AVG(m.fg_aleau), 4) AS avg_fg_aleau,
                   ROUND(AVG(m.fg_episu), 5) AS avg_fg_episu,
                   ROUND(AVG(m.calib_mae), 4) AS avg_calib_mae
            FROM sim_runs r
            LEFT JOIN sim_metrics m ON r.run_id = m.run_id
            GROUP BY r.run_id, COALESCE(m.eval_split, 'val')
            ORDER BY r.run_id ASC
            """
        ).fetchall()
        for r in rows:
            print(" ", dict(r))
