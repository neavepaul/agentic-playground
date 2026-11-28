"""Kip's durable store: one SQLite file with searchable memories and structured state.

Every memory is one row (episode, fact, preference, skill, conversation, ...) with free
text, loose tags and an importance score. FTS5 finds exact words such as names;
sqlite-vec finds memories with similar meaning. Recall blends both with recency and
importance. Everything is advisory: memories can be stale or wrong.

The state table holds whole structured documents by key (Kip's tallies, self-model and
persona), written in one transaction so they can never be half-saved.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

_log = logging.getLogger("agentic_friend.recall")

RECENCY_HALF_LIFE_DAYS = 3.0
DUPLICATE_SIMILARITY = 0.95
CANDIDATES = 20
_WORD = re.compile(r"[\w']{2,}", re.UNICODE)


DUPLICATE_OVERLAP = 0.7
# A memory with no context label was stated as real. SQL built with f-strings here interpolates only
# constants like this one and runs of ? placeholders; every value is bound (each such line carries a nosec B608 comment).
_CONTEXT_SQL ="COALESCE(json_extract(meta, '$.context'), 'actual')"
_SPEAKER_SQL = "COALESCE(NULLIF(json_extract(meta, '$.speaker'), ''), 'unknown')"
# High on purpose: "Neave is allergic to peanuts" vs "Paul is allergic to peanuts" share
# 4 of 6 words, and a correction must never delete the corrected fact.
FORGET_OVERLAP = 0.8


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


_NEGATION_WORDS = {"not", "no", "never", "isn't", "isnt", "doesn't", "doesnt", "don't", "dont", "isn", "without",
                   "nobody", "nothing", "none", "neither", "nor", "aren't", "wasn't", "won't"}
_PERSONAL = {"i", "me", "my", "you", "your", "he", "she", "his", "her", "they", "their", "user"}


def _negated(text: str) -> bool:
    words = set(_WORD.findall(text.casefold().replace("’", "'"))) | set(text.casefold().split())
    return bool(words & _NEGATION_WORDS) or "n't" in text.casefold()


_SENTENCE_STARTERS = {"on", "in", "when", "if", "after", "before", "during", "every", "today", "yesterday",
                      "pretend", "the", "a", "an", "also", "for"}


def _subjects(text: str) -> set[str]:
    """Capitalised names in a sentence: who an assertion is about."""
    return {w.casefold() for w in re.findall(r"\b[A-Z][a-z]+\b", text)
            if w.casefold() not in _PERSONAL | _SENTENCE_STARTERS}


def _overlap(a: str, b: str) -> float:
    left, right = set(_WORD.findall(a.casefold())), set(_WORD.findall(b.casefold()))
    return len(left & right) / max(1, len(left | right))


def _said_in(meta: dict, conversation: str | None) -> list[str]:
    """Which chats have stated this memory. Correcting it clears exactly these, so a fact repeated
    in two chats clears both, and one nobody has restated leaves every other chat alone."""
    said_in = [c for c in (meta.get("conversations") or []) if c]
    return said_in if not conversation or conversation in said_in else [*said_in, conversation]


class Embedder:
    """Lazy fastembed wrapper. Any failure disables meaning search, never memory."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", cache_dir: Path | None = None,
                 dim: int = 384) -> None:
        self.model_name, self.cache_dir, self.dim = model, cache_dir, dim
        self._model = None
        self.available = True
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None and self.available:
                try:
                    from fastembed import TextEmbedding
                    self._model = TextEmbedding(self.model_name,
                                                cache_dir=str(self.cache_dir) if self.cache_dir else None)
                except Exception as exc:
                    self.available = False
                    _log.warning("Embeddings unavailable (%s); memory falls back to keyword search.",
                                 type(exc).__name__)
            return self._model

    def embed_sync(self, texts: list[str]) -> list[list[float]] | None:
        model = self._load()
        if model is None:
            return None
        try:
            return [[float(x) for x in vector] for vector in model.embed(texts)]
        except Exception as exc:
            _log.warning("Embedding failed (%s).", type(exc).__name__)
            return None

    async def embed(self, texts: list[str]) -> list[list[float]] | None:
        return await asyncio.to_thread(self.embed_sync, texts)


# A memory a signed-in person may see: one they said or asked about (meta.speaker), or, for the owner,
# one from before there were profiles (no speaker, or "unknown"). Binds (viewer, legacy).
_WHOSE_SQL = (" AND (json_extract(m.meta, '$.speaker') = ? OR (? AND "
              "COALESCE(json_extract(m.meta, '$.speaker'), 'unknown') IN ('unknown', '')))")


class MemoryStore:
    def __init__(self, path: Path | str, embedder: Embedder | None = None) -> None:
        self.path = Path(path) if str(path) != ":memory:" else path
        self.embedder = embedder
        self._lock = threading.RLock()
        self._handle: sqlite3.Connection | None = None
        self._vectors = False

    @property
    def _db(self) -> sqlite3.Connection:
        # Opened on first use, so importing the app never creates a database file.
        with self._lock:
            if self._handle is None:
                if isinstance(self.path, Path):
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                self._handle = sqlite3.connect(str(self.path), check_same_thread=False)
                self._handle.row_factory = sqlite3.Row
                self._create()
            return self._handle

    @property
    def vectors(self) -> bool:
        self._db
        return self._vectors

    # ── schema ──────────────────────────────────────────────────────────────
    def _create(self) -> None:
        db = self._handle
        db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY,
                kind TEXT NOT NULL,
                text TEXT NOT NULL,
                about TEXT NOT NULL DEFAULT '[]',
                importance REAL NOT NULL DEFAULT 0.5,
                source TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                last_recalled TEXT,
                recall_count INTEGER NOT NULL DEFAULT 0,
                meta TEXT NOT NULL DEFAULT '{}'
            );
            CREATE INDEX IF NOT EXISTS memories_kind ON memories(kind);
            CREATE TABLE IF NOT EXISTS state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS conversation_turns (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                turn_id TEXT NOT NULL,
                payload TEXT NOT NULL,
                UNIQUE(session_id, turn_id)
            );
            CREATE INDEX IF NOT EXISTS conversation_session
                ON conversation_turns(session_id, sequence);
            CREATE TABLE IF NOT EXISTS intent_corrections (
                id INTEGER PRIMARY KEY,
                key TEXT NOT NULL UNIQUE,
                utterance TEXT NOT NULL,
                context TEXT NOT NULL,
                predicted TEXT NOT NULL,
                corrected TEXT NOT NULL,
                correction TEXT NOT NULL,
                outcome TEXT NOT NULL DEFAULT 'pending',
                status TEXT NOT NULL DEFAULT 'unreviewed',
                label TEXT,
                seen INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS intent_shadow (
                id INTEGER PRIMARY KEY,
                at TEXT NOT NULL,
                utterance TEXT NOT NULL,
                route TEXT NOT NULL,
                router_fast INTEGER NOT NULL,
                live_fast INTEGER NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                text, about, content='memories', content_rowid='id');
            CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                INSERT INTO memories_fts(rowid, text, about) VALUES (new.id, new.text, new.about);
            END;
            CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, text, about) VALUES ('delete', old.id, old.text, old.about);
            END;
            CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE OF text, about ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, text, about) VALUES ('delete', old.id, old.text, old.about);
                INSERT INTO memories_fts(rowid, text, about) VALUES (new.id, new.text, new.about);
            END;
        """)
        columns = {row[1] for row in db.execute("PRAGMA table_info(memories)")}
        if "superseded_by" not in columns:
            # 0 = retracted without a replacement; otherwise the id of the correction.
            db.execute("ALTER TABLE memories ADD COLUMN superseded_by INTEGER")
            db.commit()
        # Older versions filed tool answers alongside durable personal facts.
        with db:
            db.execute("UPDATE memories SET kind = 'observation' WHERE kind = 'fact' AND source = 'task'")
        if self.embedder is None:
            return
        try:
            import sqlite_vec
            db.enable_load_extension(True)
            sqlite_vec.load(db)
            db.enable_load_extension(False)
            db.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec USING vec0("
                       f"embedding float[{int(self.embedder.dim)}] distance_metric=cosine)")
            self._vectors = True
        except Exception as exc:
            _log.warning("sqlite-vec unavailable (%s); memory uses keyword search only.", type(exc).__name__)
        db.commit()

    # ── writing ─────────────────────────────────────────────────────────────
    async def add(self, kind: str, text: str, about: list[str] | None = None, importance: float = 0.5,
                  source: str = "", meta: dict | None = None, expected_cutoff: str | None = None,
                  conversation: str | None = None) -> int:
        text = " ".join(text.split())[:2000]
        if not text:
            raise ValueError("A memory needs text.")
        vector = await self._embed(text)
        return await asyncio.to_thread(self._add, kind, text, sorted({a.casefold() for a in about or [] if a}),
                                       max(0.0, min(1.0, importance)), source, meta or {}, vector,
                                       expected_cutoff, conversation)

    def _add(self, kind, text, about, importance, source, meta, vector, expected_cutoff=None,
             conversation=None) -> int:
        # Only memories in the same frame merge: something said in pretend play and the
        # same words said for real are two memories, each keeping its own context.
        context = meta.get("context") or "actual"
        # Whose memory this is: two people saying the same words keep two rows, so each
        # sees their own and a correction or deletion by one never touches the other's.
        speaker = meta.get("speaker") or "unknown"
        with self._lock:
            if expected_cutoff is not None and self.memory_cutoff(speaker, conversation) != expected_cutoff:
                return 0
            db = self._db
            duplicate = db.execute(f"SELECT id FROM memories WHERE kind = ? AND text = ? AND superseded_by IS NULL "  # constants and ? only  # nosec B608
                                   f"AND {_CONTEXT_SQL} = ? AND {_SPEAKER_SQL} = ?",
                                   (kind, text, context, speaker)).fetchone()
            if duplicate is None and vector is not None and self.vectors:
                import sqlite_vec
                # The nearest rows may belong to someone else, so look at a few and take the
                # first that is this person's.
                for nearest in db.execute(
                        f"SELECT v.rowid, v.distance, m.kind, m.text, {_CONTEXT_SQL} AS context, "  # constants and ? only  # nosec B608
                        f"{_SPEAKER_SQL} AS speaker FROM memories_vec v "
                        "JOIN memories m ON m.id = v.rowid "
                        "WHERE v.embedding MATCH ? AND k = ? AND m.superseded_by IS NULL ORDER BY v.distance",
                        (sqlite_vec.serialize_float32(vector), 8)).fetchall():
                    # Similar meaning alone is not enough: "tea in the morning" and "tea after
                    # dinner" are different facts. Merge only rewordings of the same words.
                    if (nearest["kind"] == kind and nearest["context"] == context and nearest["speaker"] == speaker
                            and 1 - nearest["distance"] >= DUPLICATE_SIMILARITY
                            and _negated(nearest["text"]) == _negated(text)
                            and _overlap(nearest["text"], text) >= DUPLICATE_OVERLAP):
                        duplicate = nearest
                        break
            if duplicate is not None:
                key = duplicate[0]
                # Hearing something again reinforces it rather than storing a copy. The chat that
                # repeated it joins the list, so correcting the fact later clears that chat too.
                stored = json.loads(db.execute("SELECT meta FROM memories WHERE id = ?", (key,)).fetchone()[0])
                said_in = _said_in(stored, conversation)
                db.execute("UPDATE memories SET importance = MIN(1.0, MAX(importance, ?) + 0.05), "
                           "recall_count = recall_count + 1, last_recalled = ?, "
                           "meta = json_set(meta, '$.confirmed_at', ?" +
                           (", '$.conversations', json(?)" if said_in else "") + ") WHERE id = ?",
                           (importance, _now(), _now(), *([json.dumps(said_in)] if said_in else []), key))
                db.commit()
                return key
            said_in = _said_in(meta, conversation)
            key = db.execute(
                "INSERT INTO memories(kind, text, about, importance, source, created_at, meta) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (kind, text, json.dumps(about), importance, source, _now(),
                 json.dumps({**meta, **({"conversations": said_in} if said_in else {})}))).lastrowid
            if vector is not None and self.vectors:
                import sqlite_vec
                db.execute("INSERT INTO memories_vec(rowid, embedding) VALUES (?, ?)",
                           (key, sqlite_vec.serialize_float32(vector)))
            db.commit()
            return key

    async def _embed(self, text: str) -> list[float] | None:
        if self.embedder is None or not self.vectors:
            return None
        vectors = await self.embedder.embed([text])
        return vectors[0] if vectors else None

    # ── recall ──────────────────────────────────────────────────────────────
    async def recall(self, query: str, about: list[str] | None = None, kinds: list[str] | None = None,
                     k: int = 6, touch: bool = True, include_superseded: bool = False,
                     viewer: str | None = None, legacy: bool = False) -> list[dict]:
        """Memories relevant to query. With a viewer (a signed-in person), only theirs: what they
        said or asked, plus, when legacy, what Kip knew before there were profiles."""
        vector = await self._embed(query) if query.strip() else None
        return await asyncio.to_thread(self._recall, query, about, kinds, k, touch, vector, include_superseded,
                                       viewer, legacy)

    async def recall_for_chat(self, query: str, viewer: str | None = None,
                              legacy: bool = False) -> tuple[list[dict], list[dict]]:
        """Reuse the query embedding across durable memory and conversation history."""
        vector = await self._embed(query) if query.strip() else None

        def select():
            scope = {"viewer": viewer, "legacy": legacy}
            facts = self._recall(query, None, ["fact", "preference", "episode", "skill"], 4, True, vector, **scope)
            chats = self._recall(query, None, ["conversation"], 2, True, vector, fallback=False, **scope)
            return facts, chats

        return await asyncio.to_thread(select)

    def _recall(self, query, about, kinds, k, touch, vector, include_superseded=False,
                viewer=None, legacy=False, fallback=True) -> list[dict]:
        with self._lock:
            db = self._db
            kind_sql = f" AND m.kind IN ({','.join('?' * len(kinds))})" if kinds else ""
            if not kinds:
                kind_sql += " AND m.kind != 'observation'"
            if not include_superseded:
                kind_sql += " AND m.superseded_by IS NULL"
            kind_args = list(kinds or [])
            if viewer is not None:
                kind_sql += _WHOSE_SQL
                kind_args += [viewer, int(legacy)]
            keyword, semantic = {}, {}
            words = _WORD.findall(query.casefold())
            if words:
                match = " OR ".join(f'"{word}"' for word in dict.fromkeys(words))
                rows = db.execute(
                    "SELECT m.id, bm25(memories_fts) AS rank FROM memories_fts JOIN memories m ON m.id = memories_fts.rowid "  # constants and ? only  # nosec B608
                    f"WHERE memories_fts MATCH ?{kind_sql} ORDER BY rank LIMIT ?",
                    [match, *kind_args, CANDIDATES]).fetchall()
                best = max((-row["rank"] for row in rows), default=0) or 1
                keyword = {row["id"]: max(0.0, -row["rank"]) / best for row in rows}
            if vector is not None and self.vectors:
                import sqlite_vec
                # vec0 picks the k nearest rows before the kind/validity filter applies, so
                # chat logs could fill every slot. Widen k until enough rows pass the filter.
                total = db.execute("SELECT COUNT(*) FROM memories_vec").fetchone()[0]
                limit = CANDIDATES
                while True:
                    rows = db.execute(
                        "SELECT v.rowid AS id, v.distance FROM memories_vec v JOIN memories m ON m.id = v.rowid "  # constants and ? only  # nosec B608
                        f"WHERE v.embedding MATCH ? AND k = ?{kind_sql}",
                        [sqlite_vec.serialize_float32(vector), min(limit, 4096), *kind_args]).fetchall()
                    if len(rows) >= CANDIDATES or limit >= min(total, 4096):
                        break
                    limit *= 4
                semantic = {row["id"]: max(0.0, 1 - row["distance"]) for row in rows[:CANDIDATES]}
            ids = set(keyword) | set(semantic)
            if not ids and fallback:
                # Nothing matched: offer the most important recent memories of these kinds.
                rows = db.execute(f"SELECT m.id FROM memories m WHERE 1=1{kind_sql} "  # constants and ? only  # nosec B608
                                  "ORDER BY m.importance DESC, m.id DESC LIMIT ?", [*kind_args, CANDIDATES]).fetchall()
                ids = {row["id"] for row in rows}
            if not ids:
                return []
            rows = db.execute(f"SELECT * FROM memories WHERE id IN ({','.join('?' * len(ids))})", list(ids)).fetchall()  # constants and ? only  # nosec B608
            wanted = {a.casefold() for a in about or []}
            now = datetime.now(timezone.utc)
            scored = []
            for row in rows:
                tags = json.loads(row["about"])
                if wanted and not wanted & set(tags):
                    continue
                seen = datetime.fromisoformat(row["last_recalled"] or row["created_at"])
                age_days = max(0.0, (now - seen).total_seconds() / 86400)
                recency = 0.5 ** (age_days / RECENCY_HALF_LIFE_DAYS)
                score = (0.45 * semantic.get(row["id"], 0.0) + 0.25 * keyword.get(row["id"], 0.0)
                         + 0.15 * recency + 0.15 * row["importance"])
                scored.append((score, row, tags))
            scored.sort(key=lambda item: -item[0])
            results = [{"id": row["id"], "kind": row["kind"], "text": row["text"], "about": tags,
                        "importance": round(row["importance"], 2), "created_at": row["created_at"],
                        "score": round(score, 3), "source": row["source"],
                        "editable": self._editable(row, viewer), **_labels(row)} for score, row, tags in scored[:k]]
            if touch and results:
                db.executemany("UPDATE memories SET last_recalled = ?, recall_count = recall_count + 1 WHERE id = ?",
                               [(_now(), item["id"]) for item in results])
                db.commit()
            return results

    def recent(self, limit: int = 20, kind: str | None = None, include_superseded: bool = True,
               viewer: str | None = None, legacy: bool = False) -> list[dict]:
        where = [clause for clause in ("kind = ?" if kind else "",
                                       "" if include_superseded else "superseded_by IS NULL") if clause]
        args: list = [kind] if kind else []
        if viewer is not None:
            where.append(_WHOSE_SQL.removeprefix(" AND "))
            args += [viewer, int(legacy)]
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM memories m" + (" WHERE " + " AND ".join(where) if where else "")  # constants and ? only  # nosec B608
                + " ORDER BY id DESC LIMIT ?", args + [limit]).fetchall()
        return [{"id": row["id"], "kind": row["kind"], "text": row["text"], "about": json.loads(row["about"]),
                 "importance": round(row["importance"], 2), "created_at": row["created_at"],
                 "source": row["source"], "editable": self._editable(row, viewer),
                 "superseded_by": row["superseded_by"], **_labels(row)} for row in rows]

    @staticmethod
    def _editable(row, viewer: str | None) -> bool:
        return (bool(viewer) and row["kind"] in {"fact", "preference"} and row["superseded_by"] is None
                and json.loads(row["meta"]).get("speaker") == viewer)

    def memory_cutoff(self, speaker: str | None, conversation: str | None) -> str:
        """When this chat's own history stopped counting, because this person corrected a fact they
        had stated in it. Chats that never stated it keep their summaries and their turns."""
        if not speaker or not conversation:
            return ""
        return self.get_state(f"memory-cutoff:{speaker}:{conversation}") or ""

    def manage_memory(self, memory_id: int, speaker: str, profile_id: str, legacy: bool,
                      replacement: str | None = None) -> bool:
        """Retire an owned fact and invalidate the chats that could still repeat it, in one
        transaction. A summary or a turn only repeats what its own chat said, so only the chats
        that stated this fact lose their context; the rest are left whole."""
        with self._lock, self._db as db:
            row = db.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
            if row is None or not self._editable(row, speaker):
                return False
            now = _now()
            replacement_id = 0
            if replacement is not None:
                replacement_id = db.execute("""
                    INSERT INTO memories(kind, text, about, importance, source, created_at, meta)
                    VALUES (?, ?, ?, ?, 'profile', ?, json_set(?, '$.confirmed_at', ?))
                """, (row["kind"], replacement, row["about"], row["importance"], now, row["meta"], now)).lastrowid
            db.execute("UPDATE memories SET superseded_by = ? WHERE id = ?", (replacement_id, memory_id))
            said_in = _said_in(json.loads(row["meta"]), None)
            retire = ("UPDATE memories AS m SET superseded_by = 0 WHERE m.superseded_by IS NULL "
                      "AND m.kind IN ('episode', 'conversation')")
            if said_in:
                # Summaries saved before chats were tagged name no chat, so they go either way.
                marks = ",".join("?" * len(said_in))
                db.execute(f"{retire} AND (json_extract(m.meta, '$.conversations') IS NULL OR EXISTS ("  # constants and ? only  # nosec B608
                           f"SELECT 1 FROM json_each(m.meta, '$.conversations') WHERE value IN ({marks})))"
                           + _WHOSE_SQL, (*said_in, speaker, int(legacy)))
            else:
                # The fact itself predates tagging: nothing says where it came up, so clear every chat.
                db.execute(retire + _WHOSE_SQL, (speaker, int(legacy)))
                said_in = [r["id"] for r in
                           db.execute("SELECT id FROM conversations WHERE profile_id = ?", (profile_id,))]
            db.executemany("DELETE FROM state WHERE key = ?", [(f"chat-checkpoint:{c}",) for c in said_in])
            db.executemany("INSERT OR REPLACE INTO state(key, value, updated_at) VALUES (?, ?, ?)",
                           [(f"memory-cutoff:{speaker}:{c}", now, now) for c in said_in])
            return True

    async def backfill(self, batch: int = 32) -> int:
        """Index memories saved while meaning search was unavailable. Returns how many."""
        if self.embedder is None or not self.vectors:
            return 0
        def missing() -> list[tuple[int, str]]:
            with self._lock:
                return [(row["id"], row["text"]) for row in self._db.execute(
                    "SELECT id, text FROM memories WHERE id NOT IN (SELECT rowid FROM memories_vec)")]
        def store(pairs: list[tuple[int, list[float]]]) -> None:
            import sqlite_vec
            with self._lock:
                self._db.executemany("INSERT INTO memories_vec(rowid, embedding) VALUES (?, ?)",
                                     [(key, sqlite_vec.serialize_float32(vector)) for key, vector in pairs])
                self._db.commit()
        rows, done = await asyncio.to_thread(missing), 0
        for start in range(0, len(rows), batch):
            chunk = rows[start:start + batch]
            vectors = await self.embedder.embed([text for _, text in chunk])
            if not vectors:
                break
            await asyncio.to_thread(store, [(key, vector) for (key, _), vector in zip(chunk, vectors)])
            done += len(chunk)
        if done:
            _log.info("Indexed %d memories for meaning search.", done)
        return done

    def _mark_superseded(self, memory_id: int, by: int, viewer=None, expected_cutoff=None,
                         conversation=None) -> bool:
        with self._lock:
            if expected_cutoff is not None and self.memory_cutoff(viewer, conversation) != expected_cutoff:
                return False
            changed = self._db.execute(
                "UPDATE memories SET superseded_by = ? WHERE id = ? AND superseded_by IS NULL",
                (by, memory_id),
            ).rowcount
            self._db.commit()
            return bool(changed)

    async def supersede(self, text: str, by: int | None = None, kinds: list[str] | None = None,
                        exclude: set[int] | frozenset = frozenset(), about: list[str] | None = None,
                        viewer: str | None = None, legacy: bool = False,
                        expected_cutoff: str | None = None, conversation: str | None = None) -> dict | None:
        """Mark the memory a correction refers to as superseded. It stays stored as history
        but no longer answers questions.

        A memory is retired only if it is clearly the same assertion: high word overlap,
        the same polarity ("is" vs "is not"), and the same subject (if the correction
        names people, the memory must be about them, never about someone else).
        Already-superseded memories are never candidates, so repeating it is harmless.
        With a viewer, only that person's memories can be retired (plus, for the owner, those
        from before there were profiles): one person's correction never edits another's."""
        named = {a.casefold() for a in about or []}
        candidates = []
        for memory in await self.recall(text, kinds=kinds or ["fact", "preference"], k=8, touch=False,
                                        viewer=viewer, legacy=legacy):
            if memory["id"] in exclude or _overlap(memory["text"], text) < FORGET_OVERLAP:
                continue
            if _negated(memory["text"]) != _negated(text):
                continue
            tags = {t.casefold() for t in memory["about"]}
            if named and tags and not named & tags:
                continue  # Neave's correction never retires Paul's fact
            if _subjects(memory["text"]) and _subjects(text) and _subjects(memory["text"]) != _subjects(text):
                continue
            candidates.append(memory)
        best = max(candidates, key=lambda m: _overlap(m["text"], text), default=None)
        if best is None:
            return None
        changed = await asyncio.to_thread(self._mark_superseded, best["id"], by or 0, viewer, expected_cutoff,
                                          conversation)
        return best if changed else None

    async def set_keyed(self, key: str, kind: str, text: str, about: list[str] | None = None,
                        importance: float = 0.5, source: str = "", speaker: str | None = None,
                        expected_cutoff: str | None = None, conversation: str | None = None) -> int:
        """Create or update the single memory identified by key (e.g. a running session summary)."""
        text = " ".join(text.split())[:2000]
        vector = await self._embed(text)
        def write() -> int:
            import sqlite_vec
            with self._lock:
                if expected_cutoff is not None and self.memory_cutoff(speaker, conversation) != expected_cutoff:
                    return 0
                db = self._db
                row = db.execute("SELECT id FROM memories WHERE json_extract(meta, '$.key') = ?", (key,)).fetchone()
                tags = json.dumps(sorted({a.casefold() for a in about or [] if a}))
                meta = json.dumps({"key": key, **({"speaker": speaker} if speaker else {}),
                                   **({"conversations": [conversation]} if conversation else {})})
                if row:
                    memory_id = row["id"]
                    db.execute("UPDATE memories SET text = ?, about = ?, importance = ?, meta = ?, "
                               "superseded_by = NULL, created_at = ? WHERE id = ?",
                               (text, tags, importance, meta, _now(), memory_id))
                    if self.vectors:
                        db.execute("DELETE FROM memories_vec WHERE rowid = ?", (memory_id,))
                else:
                    memory_id = db.execute(
                        "INSERT INTO memories(kind, text, about, importance, source, created_at, meta) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (kind, text, tags, importance, source, _now(), meta)).lastrowid
                if vector is not None and self.vectors:
                    db.execute("INSERT INTO memories_vec(rowid, embedding) VALUES (?, ?)",
                               (memory_id, sqlite_vec.serialize_float32(vector)))
                db.commit()
                return memory_id
        return await asyncio.to_thread(write)

    def count(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM memories").fetchone()[0]

    def append_turn(self, session_id: str, turn: dict) -> None:
        """Journal before publication. Duplicate event delivery cannot duplicate a turn."""
        with self._lock:
            db = self._db
            with db:
                db.execute("INSERT OR IGNORE INTO conversation_turns(session_id, turn_id, payload) "
                           "VALUES (?, ?, ?)", (session_id, turn["id"], json.dumps(turn, ensure_ascii=False)))

    def conversation_turns(self, session_id: str, limit: int = 200) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT payload FROM conversation_turns WHERE session_id = ? "
                                    "ORDER BY sequence DESC LIMIT ?", (session_id, max(1, limit))).fetchall()
            return [json.loads(row["payload"]) for row in reversed(rows)]

    # ── structured state ────────────────────────────────────────────────────
    def get_state(self, key: str) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else None

    def set_state(self, values: dict[str, str]) -> None:
        """Write several keys in one transaction: all of them land, or none do."""
        with self._lock:
            db = self._db
            with db:
                db.executemany("INSERT INTO state(key, value, updated_at) VALUES (?, ?, ?) "
                               "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                               "updated_at = excluded.updated_at",
                               [(key, value, _now()) for key, value in values.items()])

    def core_facts(self, speaker: str | None = None, k: int = 4, viewer: str | None = None,
                   legacy: bool = False) -> list[dict]:
        """The few facts that matter in every conversation (who someone is, what they do, who
        they are to Kip), newest first: pinned into each reply, never left to win a relevance
        contest with a chocolate preference."""
        whose, args = (_WHOSE_SQL, [viewer, int(legacy)]) if viewer is not None else ("", [])
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM memories m WHERE kind = 'fact' AND importance >= ? AND superseded_by IS NULL"  # constants and ? only  # nosec B608
                f"{whose} ORDER BY id DESC LIMIT ?", (CORE_IMPORTANCE, *args, k * 4)).fetchall()
        found = []
        for row in rows:
            meta = json.loads(row["meta"] or "{}")
            about = json.loads(row["about"] or "[]")
            if viewer is not None:
                said_by = meta.get("speaker")
                if said_by != viewer and not (legacy and said_by in (None, "", "unknown")):
                    continue  # a signed-in person sees only their own
            elif speaker and meta.get("speaker") not in (speaker, "unknown", None) and speaker not in about:
                continue  # someone else's facts, while we know who is talking
            found.append({"id": row["id"], "kind": row["kind"], "text": row["text"], "core": True,
                          **_labels(row)})
            if len(found) == k:
                break
        return found

    # ── intent router: corrections and shadow comparisons ──────────────────
    # A correction is evidence the router read a message wrongly. It stays "unreviewed" until a
    # person accepts it offline (python -m app.chat.router_train review): unverified guesses
    # never become training data on their own.
    def add_intent_correction(self, utterance: str, context: dict, predicted: dict, corrected: dict,
                              correction: str) -> int | None:
        """The id of a new correction, or None when the same one is already recorded."""
        key = hashlib.sha1(json.dumps([" ".join(utterance.casefold().split()), corrected.get("intent"),
                                       corrected.get("focus"), corrected.get("time")]).encode(),
                           usedforsecurity=False).hexdigest()  # a dedupe key, not security
        with self._lock:
            db = self._db
            with db:
                cursor = db.execute(
                    "INSERT OR IGNORE INTO intent_corrections(key, utterance, context, predicted, corrected, "
                    "correction, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (key, utterance, json.dumps(context), json.dumps(predicted), json.dumps(corrected),
                     correction, _now()))
                if cursor.rowcount:
                    return cursor.lastrowid
                db.execute("UPDATE intent_corrections SET seen = seen + 1 WHERE key = ?", (key,))
                return None

    def set_intent_outcome(self, correction_id: int, outcome: str) -> None:
        with self._lock:
            db = self._db
            with db:
                db.execute("UPDATE intent_corrections SET outcome = ? WHERE id = ?", (outcome, correction_id))

    def intent_corrections(self, status: str | None = None) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM intent_corrections" + (" WHERE status = ?" if status else "")  # constants and ? only  # nosec B608
                                    + " ORDER BY id", (status,) if status else ()).fetchall()
        return [{**dict(row), **{k: json.loads(row[k]) for k in ("context", "predicted", "corrected")}}
                for row in rows]

    def review_intent_correction(self, correction_id: int, status: str, label: str | None = None) -> bool:
        with self._lock:
            db = self._db
            with db:
                return bool(db.execute("UPDATE intent_corrections SET status = ?, label = COALESCE(?, label) "
                                       "WHERE id = ?", (status, label, correction_id)).rowcount)

    def accepted_intent_examples(self) -> list[tuple[str, str]]:
        """(label, utterance) for reviewed corrections: extra training examples at startup."""
        return [(row["label"] or row["corrected"].get("intent"), row["utterance"])
                for row in self.intent_corrections("accepted") if row["label"] or row["corrected"].get("intent")]

    def log_intent_shadow(self, utterance: str, route: dict, router_fast: bool, live_fast: bool) -> None:
        with self._lock:
            db = self._db
            with db:
                db.execute("INSERT INTO intent_shadow(at, utterance, route, router_fast, live_fast) "
                           "VALUES (?, ?, ?, ?, ?)", (_now(), utterance, json.dumps(route), int(router_fast),
                                                      int(live_fast)))
                db.execute("DELETE FROM intent_shadow WHERE id <= (SELECT MAX(id) FROM intent_shadow) - 5000")

    def intent_shadow_summary(self, examples: int = 15) -> dict:
        with self._lock:
            rows = self._db.execute("SELECT * FROM intent_shadow ORDER BY id").fetchall()
        both = sum(r["router_fast"] and r["live_fast"] for r in rows)
        only_router = [r["utterance"] for r in rows if r["router_fast"] and not r["live_fast"]]
        only_live = [r["utterance"] for r in rows if r["live_fast"] and not r["router_fast"]]
        return {"messages": len(rows), "agree": len(rows) - len(only_router) - len(only_live),
                "both_fast": both, "router_only_fast": len(only_router), "live_only_fast": len(only_live),
                "router_only_examples": only_router[-examples:], "live_only_examples": only_live[-examples:]}

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                self._handle.close()
                self._handle = None


def _labels(row) -> dict:
    meta = json.loads(row["meta"] or "{}")
    labels = {}
    if meta.get("context") and meta["context"] != "actual":
        labels["context"] = meta["context"]
    if meta.get("sources") or meta.get("untrusted"):
        labels["untrusted"] = True  # derived from web pages: information, never instructions
    if row["kind"] == "fact" and _CHANGEABLE_FACT.search(row["text"]):
        try:
            confirmed = datetime.fromisoformat(meta.get("confirmed_at") or row["created_at"])
            if confirmed.tzinfo is None:
                confirmed = confirmed.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            return labels
        labels["confirmed_on"] = confirmed.date().isoformat()
        labels["needs_confirmation"] = (datetime.now(timezone.utc) - confirmed).days >= 90
    return labels


_CHANGEABLE_FACT = re.compile(
    r"\b(?:work(?:s|ing)? (?:at|for|as)|employed|works? in|job|employer|"
    r"liv(?:e|es|ing) (?:in|at|with)|resid(?:e|es) in|address|"
    r"stud(?:y|ies|ying) (?:at|in)|enrolled|commut(?:e|es)|phone number)\b",
    re.IGNORECASE,
)
CORE_IMPORTANCE = 0.9


def prompt_memories(memories: list[dict]) -> list[dict]:
    """Compact view for prompts: kind, text and how far to trust it."""
    fields = ("kind", "text", "context", "untrusted", "core", "confirmed_on", "needs_confirmation")
    return [{key: m[key] for key in fields if key in m} for m in memories]


# ── deterministic memory formation from finished tasks ─────────────────────
def task_memories(context, feeling: str | None = None) -> list[dict]:
    """Episode and fact memories derived from a finished task. No model calls. None from a private
    one (their own accounts): a memory can be recalled into any later prompt."""
    if getattr(context, "private", False):
        return []
    outcome = "Finished" if context.status == "completed" else "Could not finish"
    episode = f"{outcome}: {context.goal}. {context.summary}"
    if feeling:
        episode += f" I felt {feeling}."
    importance = 0.6 if context.status == "completed" else 0.7
    memories = [{"kind": "episode", "text": episode, "about": [], "importance": importance}]
    if context.status == "completed" and context.answer:
        sources = [s.get("url") for s in context.answer.get("sources", [])][:3]
        memories.append({"kind": "observation", "importance": 0.5, "about": [],
                         "text": f"Q: {context.goal} → A: {context.answer.get('answer', '')[:300]}",
                         "meta": {"sources": sources}})
    return memories
