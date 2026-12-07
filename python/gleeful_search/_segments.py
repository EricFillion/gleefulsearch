"""Metadata shared by the Hub publisher, restore client, and local readers."""
import json
from hashlib import sha256
from pathlib import Path
import re
import struct

RECEIPT = ".gleeful-hub.json"
SEGMENTS = ".gleeful-segments"
SEGMENT_VERSION = 5


def segment_path(root, key):
    if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("invalid segment identifier")
    return Path(root) / SEGMENTS / key


def base_key(parts):
    encoded = json.dumps([(p["size"], p["sha256"]) for p in parts], separators=(",", ":"))
    return sha256(encoded.encode()).hexdigest()


def index_schema(root, *, first_implicit_id=0, materialize_ids=False):
    """Read only the tensor header and IDs. Keep memory bounded for large bases."""
    with (root / "centroids.safetensors").open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        if size > 100_000_000:
            raise ValueError("invalid centroid header")
        tensors = json.loads(stream.read(size))
        parents, children, dimension = tensors["ivf1"]["shape"]
    details_file = root / "gleeful_details.json"
    details = json.loads(details_file.read_text()) if details_file.exists() else {}
    minimum, maximum = 2**64, -1
    ids = root / "document_ids.bin"
    if ids.is_file():
        with ids.open("rb") as stream:
            magic, parents, children, rows = struct.unpack("<8sQQQ", stream.read(32))
            offset = 32 + parents * children * 24
            if magic != b"GID1\0\0\0\0" or offset + rows * 8 != ids.stat().st_size:
                raise ValueError("invalid document ID map")
            stream.seek(offset)
            for block in iter(lambda: stream.read(512 * 1024), b""):
                values = struct.unpack(f"<{len(block)//8}Q", block)
                minimum = min(minimum, min(values))
                maximum = max(maximum, max(values))
    else:
        # Text indexes can carry arbitrary user metadata. Give fully implicit IDs
        # a disjoint range in the release without modifying the archived records.
        counts = []
        implicit = explicit = 0
        for parent in range(parents):
            for child in range(children):
                records = root / "ivf" / str(parent) / str(child) / "data.jsonl"
                count = 0
                if records.is_file():
                    with records.open() as stream:
                        for line in stream:
                            value = (json.loads(line).get("metadata") or {}).get("doc_id")
                            if value is None:
                                implicit += 1
                            elif type(value) is int and 0 <= value < 2**64:
                                minimum, maximum = min(minimum, value), max(maximum, value)
                                explicit += 1
                            else:
                                raise ValueError("invalid document ID")
                            count += 1
                counts.append(count)
        if implicit and explicit:
            raise ValueError("supply document IDs for every record or leave them all implicit")
        if implicit:
            minimum, maximum = first_implicit_id, first_implicit_id + implicit - 1
            if not 0 <= minimum <= maximum < 2**64:
                raise ValueError("document ID range exceeds u64")
            if materialize_ids:
                with ids.open("xb") as out:
                    out.write(struct.pack("<8sQQQ", b"GID1\0\0\0\0", parents, children, implicit))
                    row = 0
                    for ordinal, count in enumerate(counts):
                        out.write(struct.pack("<IIQQ", *divmod(ordinal, children), row, count))
                        row += count
                    for start in range(minimum, maximum + 1, 65536):
                        count = min(65536, maximum - start + 1)
                        out.write(struct.pack(f"<{count}Q", *range(start, start + count)))
    if maximum < minimum:
        raise ValueError("cannot append to an index without document IDs")
    return {"first_id": minimum, "last_id": maximum, "dimension": dimension,
            "model": details.get("embeddings_model"), "routing": details.get("routing_encoding"),
            "byte_l2": (root / "packed_u8_1024.bin").exists(),
            "dated": (root / "document_dates.bin").exists()}


def check_append(previous, schema):
    for other in previous:
        if any(schema[k] != other[k] for k in ("dimension", "model", "routing", "byte_l2", "dated")):
            raise ValueError("segment must use the same dimensions, encoder, routing, score and date format")
        if schema["first_id"] <= other["last_id"] and other["first_id"] <= schema["last_id"]:
            raise ValueError("append segments need disjoint document ID ranges")
