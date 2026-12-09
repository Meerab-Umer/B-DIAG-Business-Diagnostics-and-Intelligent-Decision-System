"""SQLite persistence layer for B-DIAG datasets, analysis runs, agent logs, and strategies."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any

from utils.helpers import safe_json_dumps


class DatabaseManager:
    """Manages local SQLite storage for B-DIAG diagnostics history."""

    def __init__(self, db_path: str = "data/bdiag_history.db") -> None:
        self.db_path = db_path
        parent_dir = os.path.dirname(os.path.abspath(db_path))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS datasets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    filename TEXT,
                    rows INTEGER NOT NULL,
                    cols INTEGER NOT NULL,
                    quality_score REAL,
                    column_mapping_json TEXT,
                    uploaded_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS analysis_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id INTEGER,
                    business_domain TEXT NOT NULL,
                    llm_provider TEXT NOT NULL,
                    llm_model TEXT,
                    status TEXT NOT NULL,
                    verification_status TEXT,
                    summary_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (dataset_id) REFERENCES datasets(id)
                );

                CREATE TABLE IF NOT EXISTS agent_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    agent_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    execution_ms REAL,
                    summary TEXT,
                    payload_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES analysis_runs(id)
                );

                CREATE TABLE IF NOT EXISTS detected_problems (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    problem_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    metric TEXT,
                    change_pct REAL,
                    description TEXT,
                    evidence_json TEXT,
                    FOREIGN KEY (run_id) REFERENCES analysis_runs(id)
                );

                CREATE TABLE IF NOT EXISTS strategies (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    category TEXT,
                    score REAL,
                    rank INTEGER,
                    is_recommended INTEGER DEFAULT 0,
                    details_json TEXT,
                    FOREIGN KEY (run_id) REFERENCES analysis_runs(id)
                );
                """
            )

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def save_dataset_record(
        self,
        name: str,
        filename: str,
        rows: int,
        cols: int,
        quality_score: float | None = None,
        column_mapping: dict[str, Any] | None = None,
    ) -> int:
        """Insert a dataset metadata record and return its ID."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO datasets (name, filename, rows, cols, quality_score, column_mapping_json, uploaded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name,
                    filename,
                    int(rows),
                    int(cols),
                    quality_score,
                    safe_json_dumps(column_mapping or {}),
                    self._now_iso(),
                ),
            )
            return int(cursor.lastrowid)

    def create_analysis_run(
        self,
        dataset_id: int | None,
        business_domain: str,
        llm_provider: str,
        llm_model: str | None = None,
        status: str = "running",
    ) -> int:
        """Create a new diagnostic run record and return its ID."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO analysis_runs
                (dataset_id, business_domain, llm_provider, llm_model, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (dataset_id, business_domain, llm_provider, llm_model, status, self._now_iso()),
            )
            return int(cursor.lastrowid)

    def update_analysis_run(
        self,
        run_id: int,
        status: str,
        verification_status: str | None = None,
        summary: dict[str, Any] | None = None,
    ) -> None:
        """Update run status, verification verdict, and compact summary."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE analysis_runs
                SET status = ?, verification_status = ?, summary_json = ?
                WHERE id = ?
                """,
                (status, verification_status, safe_json_dumps(summary or {}), int(run_id)),
            )

    def save_agent_log(
        self,
        run_id: int,
        agent_name: str,
        status: str,
        execution_ms: float,
        summary: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        """Persist an individual agent execution log."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO agent_logs
                (run_id, agent_name, status, execution_ms, summary, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(run_id),
                    agent_name,
                    status,
                    float(execution_ms),
                    summary,
                    safe_json_dumps(payload or {}),
                    self._now_iso(),
                ),
            )

    def save_problems(self, run_id: int, problems: list[dict[str, Any]]) -> None:
        """Persist detected problems for a diagnostic run."""
        with self._connect() as conn:
            for prob in problems:
                conn.execute(
                    """
                    INSERT INTO detected_problems
                    (run_id, problem_type, severity, metric, change_pct, description, evidence_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(run_id),
                        str(prob.get("problem_type", "Unknown")),
                        str(prob.get("severity", "Medium")),
                        str(prob.get("metric", "")),
                        prob.get("change_pct"),
                        str(prob.get("description", "")),
                        safe_json_dumps(prob.get("evidence", {})),
                    ),
                )

    def save_strategies(self, run_id: int, evaluated_strategies: list[dict[str, Any]]) -> None:
        """Persist evaluated and ranked strategies for a diagnostic run."""
        with self._connect() as conn:
            for strat in evaluated_strategies:
                conn.execute(
                    """
                    INSERT INTO strategies
                    (run_id, title, category, score, rank, is_recommended, details_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(run_id),
                        str(strat.get("title", "Strategy")),
                        str(strat.get("category", "General")),
                        strat.get("overall_score"),
                        strat.get("rank"),
                        1 if strat.get("is_recommended") else 0,
                        safe_json_dumps(strat),
                    ),
                )

    def get_recent_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Retrieve recent analysis runs joined with dataset info."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.id, r.business_domain, r.llm_provider, r.llm_model, r.status,
                       r.verification_status, r.created_at, r.summary_json,
                       d.name AS dataset_name, d.rows, d.cols, d.quality_score
                FROM analysis_runs r
                LEFT JOIN datasets d ON r.dataset_id = d.id
                ORDER BY r.id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["summary"] = json.loads(item.pop("summary_json") or "{}")
            except json.JSONDecodeError:
                item["summary"] = {}
            results.append(item)
        return results

    def get_run_agent_logs(self, run_id: int) -> list[dict[str, Any]]:
        """Fetch agent logs for a given run ID."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT agent_name, status, execution_ms, summary, created_at
                FROM agent_logs
                WHERE run_id = ?
                ORDER BY id ASC
                """,
                (int(run_id),),
            ).fetchall()
        return [dict(r) for r in rows]
