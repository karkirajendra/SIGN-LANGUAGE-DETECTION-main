"""Storage for collected landmark sequences and trained-model records.

If DATABASE_URL is set (PostgreSQL or MySQL via SQLAlchemy), sequences are stored
as one row per sequence in `sign_samples`. Otherwise the original layout is used:
one .npy file per frame under DATA_PATH/<sign>/<sequence>/<frame>.npy.

Examples:
    PostgreSQL: postgresql+psycopg2://user:password@localhost:5432/signs
    MySQL:      mysql+pymysql://user:password@localhost:3306/signs
"""

import os
import shutil

import numpy as np
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Table,
    UniqueConstraint,
    create_engine,
    delete,
    func,
    insert,
    select,
)
from sqlalchemy.dialects.mysql import LONGBLOB

from signlang.config import DATA_PATH, DATABASE_URL, NUM_FEATURES, STORAGE_DTYPE

# A 30 x 1662 float32 sequence is ~200 KB, which exceeds MySQL's BLOB limit (64 KB).
BLOB = LargeBinary().with_variant(LONGBLOB(), "mysql")

metadata = MetaData()

sign_samples = Table(
    "sign_samples",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("label", String(64), nullable=False, index=True),
    Column("sequence_no", Integer, nullable=False),
    Column("frames", Integer, nullable=False),
    Column("features", Integer, nullable=False),
    Column("data", BLOB, nullable=False),  # shape (frames, features), C order, in `dtype`
    Column("dtype", String(8), nullable=False, server_default="float32"),
    Column("created_at", DateTime, server_default=func.now()),
    # One row per sign and video number; re-collecting a sign clears its rows first.
    UniqueConstraint("label", "sequence_no", name="uq_sign_sequence"),
)

model_runs = Table(
    "model_runs",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("name", String(255), nullable=False),
    Column("file_path", String(512), nullable=False),
    Column("epochs", Integer),
    Column("accuracy", Float),
    Column("created_at", DateTime, server_default=func.now()),
)

_engine = None


def using_database():
    return bool(DATABASE_URL)


def _get_engine():
    global _engine
    if _engine is None:
        _engine = create_engine(DATABASE_URL, pool_pre_ping=True)
        metadata.create_all(_engine)
    return _engine


def clear_label(label):
    """Remove previously collected sequences for one sign (database mode only).

    File mode needs no cleanup: np.save overwrites the same frame files.
    """
    if using_database():
        with _get_engine().begin() as conn:
            conn.execute(delete(sign_samples).where(sign_samples.c.label == label))


def save_sequence(label, sequence_no, frames):
    """Save one sequence of shape (sequence_length, NUM_FEATURES), stored as STORAGE_DTYPE (float16 by default).

    float16 halves the storage; the loader converts back to float32 for training.
    """
    frames = np.asarray(frames, dtype=STORAGE_DTYPE)
    if frames.ndim != 2 or frames.shape[1] != NUM_FEATURES:
        raise ValueError(f"Expected (frames, {NUM_FEATURES}) but got {frames.shape}")

    if using_database():
        with _get_engine().begin() as conn:
            conn.execute(
                insert(sign_samples).values(
                    label=label,
                    sequence_no=sequence_no,
                    frames=frames.shape[0],
                    features=frames.shape[1],
                    data=frames.tobytes(),
                    dtype=STORAGE_DTYPE,
                )
            )
    else:
        for frame_num, frame in enumerate(frames):
            path = os.path.join(DATA_PATH, label, str(sequence_no), f"{frame_num}.npy")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.save(path, frame)


def fetch_sequences(signs, no_sequences, sequence_length):
    """Return {label: [array(sequence_length, NUM_FEATURES), ...]} in sequence order."""
    result = {}
    if using_database():
        query = (
            select(
                sign_samples.c.label,
                sign_samples.c.frames,
                sign_samples.c.features,
                sign_samples.c.data,
                sign_samples.c.dtype,
            )
            .where(sign_samples.c.label.in_([str(s) for s in signs]))
            .order_by(sign_samples.c.label, sign_samples.c.sequence_no)
        )
        with _get_engine().connect() as conn:
            for label, frames, features, data, dtype in conn.execute(query):
                if frames != sequence_length or features != NUM_FEATURES:
                    raise ValueError(
                        f"Stored sequence for '{label}' is ({frames}, {features}) but the config "
                        f"expects ({sequence_length}, {NUM_FEATURES}). Re-collect the data, or "
                        f"check USE_FACE_LANDMARKS."
                    )
                arr = np.frombuffer(data, dtype=dtype).reshape(frames, features).astype(np.float32)
                result.setdefault(label, []).append(arr)
    else:
        for action in signs:
            seqs = []
            for sequence in range(no_sequences):
                seq_dir = os.path.join(DATA_PATH, str(action), str(sequence))
                if not os.path.isdir(seq_dir):
                    break  # missing sequences are reported by load_sequences
                frames = [np.load(os.path.join(seq_dir, f"{i}.npy")) for i in range(sequence_length)]
                seqs.append(np.stack(frames).astype(np.float32))
            result[str(action)] = seqs
    return result


def record_model_run(name, file_path, epochs, accuracy):
    """Log a trained model in the database (no-op in file mode)."""
    if not using_database():
        return
    with _get_engine().begin() as conn:
        conn.execute(insert(model_runs).values(name=name, file_path=file_path, epochs=epochs, accuracy=accuracy))


def count_sequences():
    """Return {sign: number of stored sequences}, for either storage mode."""
    if using_database():
        query = select(sign_samples.c.label, func.count()).group_by(sign_samples.c.label)
        with _get_engine().connect() as conn:
            return {label: int(n) for label, n in conn.execute(query)}
    counts = {}
    if not os.path.isdir(DATA_PATH):
        return counts
    for label in sorted(os.listdir(DATA_PATH)):
        label_dir = os.path.join(DATA_PATH, label)
        if os.path.isdir(label_dir):
            counts[label] = sum(1 for d in os.listdir(label_dir) if d.isdigit())
    return counts


def list_sequences(label):
    """Sequence numbers stored for one sign, in order."""
    if using_database():
        query = (
            select(sign_samples.c.sequence_no).where(sign_samples.c.label == label).order_by(sign_samples.c.sequence_no)
        )
        with _get_engine().connect() as conn:
            return [int(n) for (n,) in conn.execute(query)]
    label_dir = os.path.join(DATA_PATH, str(label))
    if not os.path.isdir(label_dir):
        return []
    return sorted(int(d) for d in os.listdir(label_dir) if d.isdigit())


def load_sequence(label, sequence_no):
    """One stored sequence as float32, shape (frames, NUM_FEATURES)."""
    if using_database():
        query = select(sign_samples.c.frames, sign_samples.c.features, sign_samples.c.data, sign_samples.c.dtype).where(
            sign_samples.c.label == label, sign_samples.c.sequence_no == sequence_no
        )
        with _get_engine().connect() as conn:
            row = conn.execute(query).first()
        if row is None:
            raise KeyError(f"No sequence {sequence_no} for '{label}'.")
        frames, features, data, dtype = row
        return np.frombuffer(data, dtype=dtype).reshape(frames, features).astype(np.float32)
    seq_dir = os.path.join(DATA_PATH, str(label), str(sequence_no))
    if not os.path.isdir(seq_dir):
        raise KeyError(f"No sequence {sequence_no} for '{label}'.")
    frame_files = sorted((f for f in os.listdir(seq_dir) if f.endswith(".npy")), key=lambda f: int(f[:-4]))
    return np.stack([np.load(os.path.join(seq_dir, f)) for f in frame_files]).astype(np.float32)


def delete_sequence(label, sequence_no):
    """Delete one stored sequence.

    File mode renumbers the rest to 0, 1, 2, ... because training stops at the first gap.
    """
    if using_database():
        with _get_engine().begin() as conn:
            conn.execute(
                delete(sign_samples).where(sign_samples.c.label == label, sign_samples.c.sequence_no == sequence_no)
            )
        return
    label_dir = os.path.join(DATA_PATH, str(label))
    seq_dir = os.path.join(label_dir, str(sequence_no))
    if not os.path.isdir(seq_dir):
        raise KeyError(f"No sequence {sequence_no} for '{label}'.")
    shutil.rmtree(seq_dir)
    remaining = list_sequences(label)
    for new_no, old_no in enumerate(remaining):
        if new_no != old_no:
            os.rename(os.path.join(label_dir, str(old_no)), os.path.join(label_dir, f"tmp_{new_no}"))
    for new_no, _ in enumerate(remaining):
        tmp = os.path.join(label_dir, f"tmp_{new_no}")
        if os.path.isdir(tmp):
            os.rename(tmp, os.path.join(label_dir, str(new_no)))
