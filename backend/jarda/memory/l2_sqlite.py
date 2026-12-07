"""Camada L2: SQLite em modo WAL + mmap + índices B-Tree para Neurônios, Sinapses e Proveniência.

Inclui sistema de migrations versionadas (tabela ``schema_migrations``) para que
o schema evolua de forma determinística sem quebrar bancos existentes.
"""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import aiosqlite
import numpy as np

from jarda.cognitive.models import (
    EpistemicType,
    EpisodicEvent,
    LineageEdge,
    Neuron,
    NeuronStatus,
    Synapse,
)

# Versão atual do schema. Incrementar sempre que houver mudança de estrutura.
SCHEMA_VERSION = 4

# Cada migration recebe a conexão e aplica alterações incrementais.
MIGRATIONS: List[Tuple[int, str, str]] = [
    # (versao, descricao, sql)
    (
        1,
        "schema_inicial",
        """
        CREATE TABLE IF NOT EXISTS neurons (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            valence REAL NOT NULL DEFAULT 0.0,
            epistemic_type TEXT NOT NULL,
            confidence REAL NOT NULL,
            relevance REAL NOT NULL,
            weight REAL NOT NULL,
            activation REAL NOT NULL,
            decay_rate REAL NOT NULL,
            last_activated_at REAL NOT NULL,
            status TEXT NOT NULL,
            source_type TEXT NOT NULL,
            source_ref TEXT NOT NULL,
            generator_model TEXT NOT NULL,
            embedding_blob BLOB,
            created_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_neurons_status ON neurons(status);
        CREATE INDEX IF NOT EXISTS idx_neurons_type ON neurons(epistemic_type);
        CREATE INDEX IF NOT EXISTS idx_neurons_weight ON neurons(weight DESC);

        CREATE TABLE IF NOT EXISTS synapses (
            source_id TEXT NOT NULL,
            target_id TEXT NOT NULL,
            weight_e REAL NOT NULL,
            type_e TEXT NOT NULL DEFAULT 'excitatory',
            utility REAL NOT NULL DEFAULT 0.0,
            updates INTEGER NOT NULL DEFAULT 1,
            updated_at REAL NOT NULL,
            PRIMARY KEY (source_id, target_id),
            FOREIGN KEY (source_id) REFERENCES neurons(id) ON DELETE CASCADE,
            FOREIGN KEY (target_id) REFERENCES neurons(id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_synapses_target ON synapses(target_id);

        CREATE TABLE IF NOT EXISTS lineage (
            child_id TEXT NOT NULL,
            parent_id TEXT NOT NULL,
            derivation_rule TEXT NOT NULL,
            created_at REAL NOT NULL,
            PRIMARY KEY (child_id, parent_id),
            FOREIGN KEY (child_id) REFERENCES neurons(id) ON DELETE CASCADE,
            FOREIGN KEY (parent_id) REFERENCES neurons(id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_lineage_parent ON lineage(parent_id);

        CREATE TABLE IF NOT EXISTS episodic_buffer (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            role TEXT NOT NULL,
            hostility_score REAL NOT NULL,
            surprise_s REAL NOT NULL,
            urgency_u REAL NOT NULL,
            impact_i REAL NOT NULL,
            noise_r REAL NOT NULL,
            consolidated INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_episodic_pending ON episodic_buffer(consolidated, created_at);

        CREATE TABLE IF NOT EXISTS feedback_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            turn_id TEXT,
            neuron_ids_json TEXT NOT NULL,
            utility_u REAL NOT NULL,
            note TEXT,
            created_at REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS network_acl (
            domain TEXT PRIMARY KEY,
            policy TEXT NOT NULL CHECK (policy IN ('ALLOW', 'BLOCK')),
            updated_at REAL NOT NULL
        );
        """,
    ),
    (
        2,
        "tabela_schema_migrations",
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            description TEXT NOT NULL,
            applied_at REAL NOT NULL
        );
        """,
    ),
    (
        3,
        "coluna_valence_neurons_e_campos_synapses",
        """
        ALTER TABLE neurons ADD COLUMN valence REAL NOT NULL DEFAULT 0.0;
        ALTER TABLE synapses ADD COLUMN type_e TEXT NOT NULL DEFAULT 'excitatory';
        ALTER TABLE synapses ADD COLUMN utility REAL NOT NULL DEFAULT 0.0;
        ALTER TABLE synapses ADD COLUMN updates INTEGER NOT NULL DEFAULT 1;
        """,
    ),
    (
        4,
        "garantir_tabela_schema_migrations_se_faltando",
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            description TEXT NOT NULL,
            applied_at REAL NOT NULL
        );
        """,
    ),
]


class L2SQLiteStore:
    """Persistência relacional ACID para o grafo Visão + Data + Neurônio Digital.

    Usa migrations versionadas para que o schema evolua sem quebrar bancos
    já existentes (nenhuma preocupação manual com ALTER TABLE).
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[aiosqlite.Connection] = None

    async def initialize(self) -> None:
        self._conn = await aiosqlite.connect(self.db_path.as_posix())
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode = WAL;")
        await self._conn.execute("PRAGMA synchronous = NORMAL;")
        await self._conn.execute("PRAGMA mmap_size = 268435456;")
        await self._conn.execute("PRAGMA foreign_keys = ON;")
        await self._run_migrations()
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("L2SQLiteStore não inicializado. Chame initialize() primeiro.")
        return self._conn

    async def _run_migrations(self) -> None:
        """Aplica migrations pendentes de forma idempotente e ordenada."""
        # Garante que a tabela de controle exista (migracao 2 / 4)
        await self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                description TEXT NOT NULL,
                applied_at REAL NOT NULL
            );
            """
        )
        applied = {
            row["version"]
            for row in await (await self.conn.execute("SELECT version FROM schema_migrations")).fetchall()
        }

        for version, description, sql in MIGRATIONS:
            if version in applied:
                continue
            statements = [s.strip() for s in sql.split(";") if s.strip()]
            for stmt in statements:
                await self.conn.execute(stmt)
            await self.conn.execute(
                "INSERT INTO schema_migrations (version, description, applied_at) VALUES (?, ?, ?)",
                (version, description, time.time()),
            )
            applied.add(version)

    async def clear_neural_data(self) -> None:
        """Remove todos os neurônios, sinapses, linhagem, episódios e feedbacks."""
        for table in ("neurons", "synapses", "lineage", "episodic_buffer", "feedback_log"):
            await self.conn.execute(f"DELETE FROM {table}")
        await self.conn.commit()

    async def _row_to_neuron(self, row: aiosqlite.Row) -> Neuron:
        return Neuron(
            id=row["id"],
            content=row["content"],
            valence=row.get("valence", 0.0),
            epistemic_type=EpistemicType(row["epistemic_type"]),
            confidence=row["confidence"],
            relevance=row["relevance"],
            weight=row["weight"],
            activation=row["activation"],
            decay_rate=row["decay_rate"],
            last_activated_at=row["last_activated_at"],
            status=NeuronStatus(row["status"]),
            source_type=row["source_type"],
            source_ref=row["source_ref"],
            generator_model=row["generator_model"],
            created_at=row["created_at"],
        )

    async def upsert_neuron(self, neuron: Neuron, embedding: Optional[np.ndarray] = None) -> None:
        blob = embedding.astype(np.float32).tobytes() if embedding is not None else None
        await self.conn.execute(
            """
            INSERT INTO neurons (
                id, content, valence, epistemic_type, confidence, relevance, weight,
                activation, decay_rate, last_activated_at, status,
                source_type, source_ref, generator_model, embedding_blob, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                content = excluded.content,
                valence = excluded.valence,
                epistemic_type = excluded.epistemic_type,
                confidence = excluded.confidence,
                relevance = excluded.relevance,
                weight = excluded.weight,
                activation = excluded.activation,
                decay_rate = excluded.decay_rate,
                last_activated_at = excluded.last_activated_at,
                status = excluded.status,
                source_type = excluded.source_type,
                source_ref = excluded.source_ref,
                generator_model = excluded.generator_model,
                embedding_blob = COALESCE(excluded.embedding_blob, neurons.embedding_blob)
            """,
            (
                neuron.id,
                neuron.content,
                neuron.valence,
                neuron.epistemic_type.value,
                neuron.confidence,
                neuron.relevance,
                neuron.weight,
                neuron.activation,
                neuron.decay_rate,
                neuron.last_activated_at,
                neuron.status.value,
                neuron.source_type,
                neuron.source_ref,
                neuron.generator_model,
                blob,
                neuron.created_at,
            ),
        )
        await self.conn.commit()

    async def get_neuron(self, neuron_id: str) -> Optional[Neuron]:
        async with self.conn.execute("SELECT * FROM neurons WHERE id = ?", (neuron_id,)) as cur:
            row = await cur.fetchone()
            return self._row_to_neuron(row) if row else None

    async def list_neurons(self, include_invalidated: bool = True) -> List[Neuron]:
        sql = "SELECT * FROM neurons"
        if not include_invalidated:
            sql += " WHERE status NOT IN ('INVALIDATED', 'PRUNED')"
        sql += " ORDER BY weight DESC, confidence DESC"
        async with self.conn.execute(sql) as cur:
            rows = await cur.fetchall()
            return [self._row_to_neuron(r) for r in rows]

    async def get_all_embeddings(self) -> List[Tuple[str, np.ndarray]]:
        async with self.conn.execute(
            "SELECT id, embedding_blob FROM neurons WHERE embedding_blob IS NOT NULL AND status != 'PRUNED'"
        ) as cur:
            rows = await cur.fetchall()
            result: List[Tuple[str, np.ndarray]] = []
            for r in rows:
                vec = np.frombuffer(r["embedding_blob"], dtype=np.float32).copy()
                result.append((r["id"], vec))
            return result

    async def update_neurons_bulk(self, neurons: Sequence[Neuron]) -> None:
        await self.conn.executemany(
            """
            UPDATE neurons
            SET confidence = ?, weight = ?, activation = ?, last_activated_at = ?,
                status = ?, epistemic_type = ?
            WHERE id = ?
            """,
            [
                (
                    n.confidence,
                    n.weight,
                    n.activation,
                    n.last_activated_at,
                    n.status.value,
                    n.epistemic_type.value,
                    n.id,
                )
                for n in neurons
            ],
        )
        await self.conn.commit()

    async def upsert_synapse(self, synapse: Synapse) -> None:
        if synapse.source_id == synapse.target_id:
            return
        await self.conn.execute(
            """
            INSERT INTO synapses (source_id, target_id, weight_e, type_e, utility, updates, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_id, target_id) DO UPDATE SET
                weight_e = excluded.weight_e,
                type_e = excluded.type_e,
                utility = excluded.utility,
                updates = excluded.updates,
                updated_at = excluded.updated_at
            """,
            (
                synapse.source_id,
                synapse.target_id,
                synapse.weight_e,
                synapse.type_e,
                synapse.utility,
                synapse.updates,
                synapse.updated_at,
            ),
        )
        await self.conn.commit()

    async def delete_synapse(self, source_id: str, target_id: str) -> None:
        await self.conn.execute(
            "DELETE FROM synapses WHERE source_id = ? AND target_id = ?",
            (source_id, target_id),
        )
        await self.conn.commit()

    async def list_synapses(self) -> List[Synapse]:
        async with self.conn.execute("SELECT * FROM synapses") as cur:
            rows = await cur.fetchall()
            return [
                Synapse(
                    source_id=r["source_id"],
                    target_id=r["target_id"],
                    weight_e=r["weight_e"],
                    type_e=r.get("type_e", "excitatory"),
                    utility=r.get("utility", 0.0),
                    updates=r.get("updates", 1),
                    updated_at=r["updated_at"],
                )
                for r in rows
            ]

    async def add_lineage(self, edge: LineageEdge) -> None:
        if edge.child_id == edge.parent_id:
            return
        await self.conn.execute(
            """
            INSERT OR IGNORE INTO lineage (child_id, parent_id, derivation_rule, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (edge.child_id, edge.parent_id, edge.derivation_rule, edge.created_at),
        )
        await self.conn.commit()

    async def list_lineage(self) -> List[LineageEdge]:
        async with self.conn.execute("SELECT * FROM lineage") as cur:
            rows = await cur.fetchall()
            return [
                LineageEdge(
                    child_id=r["child_id"],
                    parent_id=r["parent_id"],
                    derivation_rule=r["derivation_rule"],
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    async def get_lineage_subgraph(self, root_id: str) -> Dict[str, Any]:
        """Retorna ancestrais e descendentes de um neurônio para inspeção visual."""
        edges = await self.list_lineage()
        parents_of: Dict[str, List[Tuple[str, str]]] = {}
        children_of: Dict[str, List[Tuple[str, str]]] = {}
        for e in edges:
            parents_of.setdefault(e.child_id, []).append((e.parent_id, e.derivation_rule))
            children_of.setdefault(e.parent_id, []).append((e.child_id, e.derivation_rule))

        descendants: List[Dict[str, Any]] = []
        visited = {root_id}
        q = deque([(root_id, 0)])
        while q:
            curr, depth = q.popleft()
            for child_id, rule in children_of.get(curr, []):
                if child_id not in visited:
                    visited.add(child_id)
                    n = await self.get_neuron(child_id)
                    descendants.append(
                        {
                            "id": child_id,
                            "parent_id": curr,
                            "depth": depth + 1,
                            "rule": rule,
                            "content": n.content if n else "",
                            "confidence": n.confidence if n else 0.0,
                            "status": n.status.value if n else "UNKNOWN",
                        }
                    )
                    q.append((child_id, depth + 1))

        ancestors: List[Dict[str, Any]] = []
        visited_up = {root_id}
        q_up = deque([(root_id, 0)])
        while q_up:
            curr, depth = q_up.popleft()
            for parent_id, rule in parents_of.get(curr, []):
                if parent_id not in visited_up:
                    visited_up.add(parent_id)
                    n = await self.get_neuron(parent_id)
                    ancestors.append(
                        {
                            "id": parent_id,
                            "child_id": curr,
                            "depth": depth + 1,
                            "rule": rule,
                            "content": n.content if n else "",
                            "confidence": n.confidence if n else 0.0,
                            "status": n.status.value if n else "UNKNOWN",
                        }
                    )
                    q_up.append((parent_id, depth + 1))

        return {"root_id": root_id, "ancestors": ancestors, "descendants": descendants}

    async def add_episodic_event(self, event: EpisodicEvent) -> None:
        await self.conn.execute(
            """
            INSERT OR REPLACE INTO episodic_buffer (
                id, content, role, hostility_score, surprise_s, urgency_u, impact_i, noise_r, consolidated, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.id,
                event.content,
                event.role,
                event.hostility_score,
                event.surprise_s,
                event.urgency_u,
                event.impact_i,
                event.noise_r,
                1 if event.consolidated else 0,
                event.created_at,
            ),
        )
        await self.conn.commit()

    async def list_pending_episodic(self) -> List[EpisodicEvent]:
        async with self.conn.execute(
            "SELECT * FROM episodic_buffer WHERE consolidated = 0 ORDER BY created_at ASC"
        ) as cur:
            rows = await cur.fetchall()
            return [
                EpisodicEvent(
                    id=r["id"],
                    content=r["content"],
                    role=r["role"],
                    hostility_score=r["hostility_score"],
                    surprise_s=r["surprise_s"],
                    urgency_u=r["urgency_u"],
                    impact_i=r["impact_i"],
                    noise_r=r["noise_r"],
                    consolidated=bool(r["consolidated"]),
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    async def mark_episodic_consolidated(self, event_ids: Sequence[str]) -> None:
        if not event_ids:
            return
        await self.conn.executemany(
            "UPDATE episodic_buffer SET consolidated = 1 WHERE id = ?",
            [(eid,) for eid in event_ids],
        )
        await self.conn.commit()

    async def log_feedback(self, turn_id: Optional[str], neuron_ids: List[str], utility_u: float, note: str = "") -> None:
        await self.conn.execute(
            "INSERT INTO feedback_log (turn_id, neuron_ids_json, utility_u, note, created_at) VALUES (?, ?, ?, ?, ?)",
            (turn_id, json.dumps(neuron_ids), utility_u, note, time.time()),
        )
        await self.conn.commit()

    async def set_domain_policy(self, domain: str, policy: str) -> None:
        await self.conn.execute(
            """
            INSERT INTO network_acl (domain, policy, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(domain) DO UPDATE SET policy = excluded.policy, updated_at = excluded.updated_at
            """,
            (domain.lower().strip(), policy.upper(), time.time()),
        )
        await self.conn.commit()

    async def get_domain_acl(self) -> Dict[str, List[str]]:
        async with self.conn.execute("SELECT domain, policy FROM network_acl ORDER BY domain") as cur:
            rows = await cur.fetchall()
            allowed = [r["domain"] for r in rows if r["policy"] == "ALLOW"]
            blocked = [r["domain"] for r in rows if r["policy"] == "BLOCK"]
            return {"allowed": allowed, "blocked": blocked}
