"""SQLite storage for parsed Power.log matches, turn replays, and patch-isolated opponent libraries."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import asdict
from pathlib import Path

from .powerlog_parser import ParsedMatch


class MatchStore:
    def __init__(self, db_path: str | Path = "data/autotavern.db"):
        self._is_memory = str(db_path) == ":memory:"
        self.db_path = Path(db_path) if not self._is_memory else Path(":memory:")
        self._mem_conn: sqlite3.Connection | None = None
        if self._is_memory:
            self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._mem_conn.row_factory = sqlite3.Row
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        if self._mem_conn is not None:
            return self._mem_conn
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS matches (
                    match_id TEXT PRIMARY KEY,
                    patch_version TEXT NOT NULL,
                    mmr_estimate INTEGER DEFAULT 0,
                    local_hero TEXT DEFAULT '',
                    final_placement INTEGER DEFAULT 0,
                    n_turns INTEGER DEFAULT 0,
                    created_at REAL NOT NULL,
                    meta_json TEXT DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS turn_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    match_id TEXT NOT NULL,
                    turn INTEGER NOT NULL,
                    phase TEXT NOT NULL,
                    snapshot_json TEXT NOT NULL,
                    FOREIGN KEY (match_id) REFERENCES matches(match_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS opponent_boards (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    match_id TEXT NOT NULL,
                    patch_version TEXT NOT NULL,
                    turn INTEGER NOT NULL,
                    tier INTEGER NOT NULL,
                    mmr_bucket INTEGER DEFAULT 0,
                    hero_card_id TEXT DEFAULT '',
                    total_stats INTEGER DEFAULT 0,
                    board_size INTEGER DEFAULT 0,
                    board_json TEXT NOT NULL,
                    player_id INTEGER,
                    snapshot_turn INTEGER,
                    observation_source TEXT,
                    FOREIGN KEY (match_id) REFERENCES matches(match_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_opp_patch_turn
                    ON opponent_boards (patch_version, turn);
                """
            )
            conn.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(opponent_boards)")}
            if "player_id" not in columns:
                conn.execute("ALTER TABLE opponent_boards ADD COLUMN player_id INTEGER")
            if "snapshot_turn" not in columns:
                conn.execute("ALTER TABLE opponent_boards ADD COLUMN snapshot_turn INTEGER")
            if "observation_source" not in columns:
                conn.execute("ALTER TABLE opponent_boards ADD COLUMN observation_source TEXT")

    def ingest_match(self, match: ParsedMatch) -> dict:
        mmr_bucket = (match.mmr_estimate // 1000) * 1000 if match.mmr_estimate > 0 else 0
        observations = set()
        with self._conn() as conn:
            conn.execute("DELETE FROM turn_snapshots WHERE match_id = ?", (match.match_id,))
            conn.execute("DELETE FROM opponent_boards WHERE match_id = ?", (match.match_id,))
            conn.execute(
                """
                INSERT OR REPLACE INTO matches
                (match_id, patch_version, mmr_estimate, local_hero, final_placement, n_turns, created_at, meta_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    match.match_id,
                    match.patch_version,
                    match.mmr_estimate,
                    match.local_hero,
                    match.final_placement,
                    len(match.turns),
                    time.time(),
                    json.dumps({"lobby_races": match.lobby_races}),
                ),
            )
            for snap in match.turns:
                conn.execute(
                    "INSERT INTO turn_snapshots (match_id, turn, phase, snapshot_json) VALUES (?, ?, ?, ?)",
                    (match.match_id, snap.turn, snap.phase, json.dumps(asdict(snap))),
                )
                for opp in snap.opponents:
                    observed_turn = opp.observed_turn
                    if not opp.board or opp.player_id <= 0 or observed_turn != snap.turn or snap.turn < 1:
                        continue
                    identity = (opp.player_id, observed_turn)
                    if identity in observations:
                        continue
                    observations.add(identity)
                    board = [asdict(minion) for minion in opp.board]
                    for minion in board:
                        for stat in ("atk", "hp"):
                            if minion[f"permanent_{stat}"] is not None:
                                minion[stat] = minion[f"permanent_{stat}"]
                    total_stats = sum(m["atk"] + m["hp"] for m in board)
                    conn.execute(
                        """
                        INSERT INTO opponent_boards
                        (match_id, patch_version, turn, tier, mmr_bucket, hero_card_id, total_stats, board_size,
                         board_json, player_id, snapshot_turn, observation_source)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            match.match_id,
                            match.patch_version,
                            observed_turn,
                            opp.tier,
                            mmr_bucket,
                            opp.hero_card_id,
                            total_stats,
                            len(board),
                            json.dumps(board),
                            opp.player_id,
                            snap.turn,
                            opp.observation_source or "unspecified",
                        ),
                    )
        return {
            "match_id": match.match_id,
            "patch_version": match.patch_version,
            "turns": len(match.turns),
            "opponent_boards_added": len(observations),
        }

    def list_matches(self, patch_version: str | None = None, limit: int = 50) -> list[dict]:
        with self._conn() as conn:
            if patch_version:
                rows = conn.execute(
                    "SELECT * FROM matches WHERE patch_version = ? ORDER BY created_at DESC LIMIT ?",
                    (patch_version, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM matches ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
        return [dict(r) for r in rows]

    def get_match_turns(self, match_id: str) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT turn, phase, snapshot_json FROM turn_snapshots WHERE match_id = ? ORDER BY id ASC",
                (match_id,),
            ).fetchall()
        return [json.loads(r["snapshot_json"]) for r in rows]

    def opponent_library_stats(self, patch_version: str | None = None) -> dict:
        with self._conn() as conn:
            patches = [
                r["patch_version"]
                for r in conn.execute("SELECT DISTINCT patch_version FROM matches ORDER BY patch_version DESC").fetchall()
            ]
            where = "WHERE patch_version = ?" if patch_version else ""
            params = (patch_version,) if patch_version else ()
            total_matches = conn.execute(f"SELECT COUNT(*) AS c FROM matches {where}", params).fetchone()["c"]
            board_filter = "WHERE player_id IS NOT NULL" + (" AND patch_version = ?" if patch_version else "")
            total_boards = conn.execute(
                f"SELECT COUNT(*) AS c FROM opponent_boards {board_filter}", params
            ).fetchone()["c"]
            legacy_filter = board_filter.replace("IS NOT NULL", "IS NULL")
            legacy_boards = conn.execute(f"SELECT COUNT(*) AS c FROM opponent_boards {legacy_filter}", params).fetchone()["c"]
            by_turn = [
                dict(r)
                for r in conn.execute(
                    f"""
                    SELECT turn,
                           COUNT(*) AS count,
                           ROUND(AVG(total_stats), 1) AS avg_stats,
                           ROUND(AVG(tier), 2) AS avg_tier,
                           ROUND(AVG(board_size), 2) AS avg_size
                    FROM opponent_boards
                    {board_filter}
                    GROUP BY turn
                    ORDER BY turn ASC
                    """,
                    params,
                ).fetchall()
            ]
        return {
            "patches": patches,
            "active_patch_filter": patch_version,
            "total_matches": total_matches,
            "total_opponent_boards": total_boards,
            "legacy_opponent_boards_excluded": legacy_boards,
            "by_turn": by_turn,
        }

    def export_opponent_library(
        self,
        out_path: str | Path,
        patch_version: str | None = None,
        min_mmr: int = 0,
    ) -> dict:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        clauses = ["player_id IS NOT NULL", "mmr_bucket >= ?"]
        params: list = [min_mmr]
        if patch_version:
            clauses.append("patch_version = ?")
            params.append(patch_version)
        sql = f"SELECT * FROM opponent_boards WHERE {' AND '.join(clauses)} ORDER BY turn ASC"
        count = 0
        with self._conn() as conn, open(out, "w", encoding="utf-8") as f:
            for row in conn.execute(sql, params):
                rec = {
                    "match_id": row["match_id"],
                    "patch_version": row["patch_version"],
                    "turn": row["turn"],
                    "observed_turn": row["turn"],
                    "snapshot_turn": row["snapshot_turn"],
                    "player_id": row["player_id"],
                    "observation_source": row["observation_source"] or "unspecified",
                    "tier": row["tier"],
                    "mmr_bucket": row["mmr_bucket"],
                    "mmr_source": "local_player_estimate" if row["mmr_bucket"] > 0 else "unknown",
                    "hero_card_id": row["hero_card_id"],
                    "total_stats": row["total_stats"],
                    "board": json.loads(row["board_json"]),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                count += 1
        return {"path": str(out), "exported_boards": count}
