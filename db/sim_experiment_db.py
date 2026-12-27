# Task3 / Task4 结构光显微超分辨率 (SIM) 独立实验数据库 (SQLite3)
# 独立于 Task2 自然图像数据库，记录 SIM 多帧光学超分实验配置、物理约束权重、多测试集切片以及 PSNR/SSIM/NRMSE/FWHM/RSE 指标。

import argparse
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
    """记录一条 SIM 实验 run 到 sim_runs 表并返回 run_id。

    新实验入库规范：
    - 非训练/纯评估 run 应在 ``loss_config`` 中注明 ``run_type=eval_only``
      （训练 run 注明 ``run_type=train``）。
    - 新实验的光学指标（``squirrel_rse``、``model_fwhm_px``、``gt_fwhm_px``）
      应尽量通过 :func:`log_sim_metric` 与像素指标（``model_psnr``、``model_ssim``）
      同步入库，不要只写在 Markdown 报告里。
    - 废稿/勘误只允许写入 ``sim_run_corrections`` 表，禁止 ``DELETE`` 或覆写历史行。
    """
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
    """记录单样本评估指标到 sim_metrics 表。

    新实验入库规范：
    - 光学指标（``squirrel_rse``、``model_fwhm_px``、``gt_fwhm_px``）应尽量与像素指标
      （``model_psnr``、``model_ssim``）同步入库，不要只写在 Markdown 报告里。
    - 对应 run 若为非训练/纯评估，应在 ``sim_runs.loss_config`` 中注明 ``run_type=eval_only``
      （训练 run 为 ``run_type=train``）。
    - 废稿/勘误只允许写入 ``sim_run_corrections`` 表，禁止 ``DELETE`` 或覆写历史行。
    """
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


def log_sim_correction(
    run_id: int,
    field: str,
    original_value: str | None,
    corrected_value: str,
    reason: str,
    evidence_script: str,
    db_path: Path = SIM_DB_PATH,
) -> int:
    """向 sim_run_corrections 表追加一条勘误/废稿说明（禁止 DELETE 或覆写历史行）。"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_sim_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sim_run_corrections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                field TEXT NOT NULL,
                original_value TEXT,
                corrected_value TEXT NOT NULL,
                reason TEXT NOT NULL,
                evidence_script TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        cur = conn.execute(
            """
            INSERT INTO sim_run_corrections (
                run_id, field, original_value, corrected_value, reason, evidence_script, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, field, original_value, corrected_value, reason, evidence_script, now),
        )
        return int(cur.lastrowid)


def audit_sim_db(db_path: Path = SIM_DB_PATH, recent_limit: int = 10) -> dict:
    """以严格只读模式 (mode=ro) 审计 sim_experiments.db 的完整性与指标覆盖率。"""
    resolved = Path(db_path).resolve()
    uri = f"{resolved.as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        total_runs = conn.execute("SELECT COUNT(*) AS cnt FROM sim_runs").fetchone()["cnt"]

        runs_without_metrics = [
            dict(r)
            for r in conn.execute(
                """
                SELECT r.run_id,
                       COALESCE(r.task_tag, 'Task3') AS task_tag,
                       r.model_name,
                       r.created_at
                FROM sim_runs r
                LEFT JOIN sim_metrics m ON r.run_id = m.run_id
                GROUP BY r.run_id
                HAVING COUNT(m.metric_id) = 0
                ORDER BY r.run_id ASC
                """
            ).fetchall()
        ]

        # 读取 sim_run_corrections 中的状态标记（若表存在）
        corrected_status = {}
        has_corr = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sim_run_corrections'"
        ).fetchone()
        if has_corr:
            for r in conn.execute(
                "SELECT run_id, corrected_value FROM sim_run_corrections WHERE field = 'status'"
            ).fetchall():
                corrected_status[r["run_id"]] = r["corrected_value"]

        null_meta_rows = conn.execute(
            """
            SELECT run_id, epochs, best_loss, ckpt_path
            FROM sim_runs
            WHERE best_loss IS NULL OR ckpt_path IS NULL
            """
        ).fetchall()
        null_meta_eval_only = [r["run_id"] for r in null_meta_rows if r["epochs"] == 0]
        null_meta_train = [r["run_id"] for r in null_meta_rows if r["epochs"] != 0]

        tag_coverage = [
            dict(r)
            for r in conn.execute(
                """
                SELECT COALESCE(r.task_tag, 'Task3') AS task_tag,
                       COUNT(DISTINCT r.run_id) AS n_runs,
                       COUNT(m.metric_id) AS n_metrics,
                       SUM(CASE WHEN m.model_psnr IS NOT NULL THEN 1 ELSE 0 END) AS n_psnr,
                       SUM(CASE WHEN m.model_ssim IS NOT NULL THEN 1 ELSE 0 END) AS n_ssim,
                       SUM(CASE WHEN m.squirrel_rse IS NOT NULL THEN 1 ELSE 0 END) AS n_rse,
                       SUM(CASE WHEN m.model_fwhm_px IS NOT NULL THEN 1 ELSE 0 END) AS n_fwhm
                FROM sim_runs r
                LEFT JOIN sim_metrics m ON r.run_id = m.run_id
                GROUP BY COALESCE(r.task_tag, 'Task3')
                ORDER BY task_tag ASC
                """
            ).fetchall()
        ]

        recent_runs = [
            dict(r)
            for r in conn.execute(
                """
                SELECT r.run_id,
                       COALESCE(r.task_tag, 'Task3') AS task_tag,
                       r.model_name,
                       r.created_at,
                       COALESCE(r.loss_config, '') AS loss_config,
                       COUNT(m.metric_id) AS n_metrics,
                       SUM(CASE WHEN m.model_psnr IS NOT NULL THEN 1 ELSE 0 END) AS n_psnr,
                       SUM(CASE WHEN m.model_ssim IS NOT NULL THEN 1 ELSE 0 END) AS n_ssim,
                       SUM(CASE WHEN m.squirrel_rse IS NOT NULL THEN 1 ELSE 0 END) AS n_rse,
                       SUM(CASE WHEN m.model_fwhm_px IS NOT NULL THEN 1 ELSE 0 END) AS n_fwhm
                FROM sim_runs r
                LEFT JOIN sim_metrics m ON r.run_id = m.run_id
                GROUP BY r.run_id
                ORDER BY r.run_id DESC
                LIMIT ?
                """,
                (recent_limit,),
            ).fetchall()
        ]
    finally:
        conn.close()

    def _pct(num: int, den: int) -> str:
        return f"{(100.0 * num / den):5.1f}%" if den > 0 else "  N/A"

    print(f"=== SIM DB 只读审计报告 (mode=ro) ===")
    print(f"DB 路径: {resolved}")
    print(f"总 run 数: {total_runs}")
    untracked_empty = [r for r in runs_without_metrics if r["run_id"] not in corrected_status]
    tracked_empty = [r for r in runs_without_metrics if r["run_id"] in corrected_status]
    print(
        f"无 metrics 的 run 数: {len(runs_without_metrics)} "
        f"(已登记废稿/历史空壳: {len(tracked_empty)}, 未登记异常: {len(untracked_empty)})"
    )
    if tracked_empty:
        for r in tracked_empty:
            st = corrected_status[r["run_id"]]
            print(
                f"  - [已登记:{st}] run_id={r['run_id']} | task_tag={r['task_tag']} | "
                f"model={r['model_name']} | created_at={r['created_at']}"
            )
    if untracked_empty:
        for r in untracked_empty:
            print(
                f"  - [未登记] run_id={r['run_id']} | task_tag={r['task_tag']} | "
                f"model={r['model_name']} | created_at={r['created_at']}"
            )
    print(
        f"best_loss / ckpt_path 为空的 run 数: {len(null_meta_rows)} "
        f"(eval_only epochs=0: {len(null_meta_eval_only)}, 训练 run 异常缺失: {len(null_meta_train)})"
    )

    print("\n--- 各 task_tag 指标覆盖率 (按 metric 行) ---")
    for row in tag_coverage:
        n_m = row["n_metrics"]
        print(
            f"  [{row['task_tag']}] runs={row['n_runs']}, metrics={n_m} | "
            f"psnr={_pct(row['n_psnr'], n_m)} ({row['n_psnr']}/{n_m}), "
            f"ssim={_pct(row['n_ssim'], n_m)} ({row['n_ssim']}/{n_m}), "
            f"rse={_pct(row['n_rse'], n_m)} ({row['n_rse']}/{n_m}), "
            f"fwhm={_pct(row['n_fwhm'], n_m)} ({row['n_fwhm']}/{n_m})"
        )

    print(f"\n--- 近 {len(recent_runs)} 个新 run 完整性摘要 ---")
    for r in recent_runs:
        n_m = r["n_metrics"]
        cfg_preview = r["loss_config"] if len(r["loss_config"]) <= 60 else r["loss_config"][:57] + "..."
        print(
            f"  run_id={r['run_id']} | {r['task_tag']} | {r['model_name']} | {r['created_at']} | "
            f"metrics={n_m} (psnr={r['n_psnr']}, ssim={r['n_ssim']}, rse={r['n_rse']}, fwhm={r['n_fwhm']}) | "
            f"loss_config='{cfg_preview}'"
        )

    return {
        "db_path": str(resolved),
        "total_runs": total_runs,
        "runs_without_metrics": runs_without_metrics,
        "tag_coverage": tag_coverage,
        "recent_runs": recent_runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task3/Task4 SIM 实验数据库管理工具")
    parser.add_argument("--audit", action="store_true", help="以只读模式 (mode=ro) 审计数据库完整性")
    parser.add_argument("--db", type=Path, default=SIM_DB_PATH, help="数据库文件路径")
    args = parser.parse_args()

    if args.audit:
        audit_sim_db(args.db)
    else:
        init_sim_db(args.db)
        print(f"SIM 实验数据库已就绪: {args.db}")
        with get_sim_connection(args.db) as conn:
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
