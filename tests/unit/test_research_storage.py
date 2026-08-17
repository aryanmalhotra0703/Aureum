"""
tests/unit/test_research_storage.py

Confirms research/storage.py's versioning actually works: old versions
are never overwritten, "latest" resolves correctly, data round-trips
accurately, manifests capture the right metadata, and raw/processed
categories stay separate.

Isolation note: these tests redirect research.storage.DATA_ROOT to a
pytest tmp_path for the duration of each test, rather than touching
the real data/ folder. An earlier version of this fixture called
shutil.rmtree() directly on the real DATA_ROOT to reset state between
tests — which deleted real content outside the tests' own scope,
including the committed data/raw/.gitkeep and data/processed/.gitkeep
placeholders, and would have deleted any real locally-saved datasets
too. Tests must never operate on the real data/ directory.
"""
import pandas as pd
import pytest

import research.storage as storage_module
from research.storage import (
    get_manifest,
    list_datasets,
    list_versions,
    load_dataset,
    save_dataset,
)


@pytest.fixture(autouse=True)
def isolated_data_root(tmp_path, monkeypatch):
    """Redirects DATA_ROOT to a fresh pytest temp directory for each
    test, so these tests can never touch the real data/ folder."""
    monkeypatch.setattr(storage_module, "DATA_ROOT", tmp_path / "data")


def make_df(n=3, start_price=100.0):
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="1min"),
        "close": [start_price + i for i in range(n)],
    })


def test_first_save_creates_version_1():
    version = save_dataset("test_ds", make_df(), category="raw", source="unit_test")
    assert version == 1


def test_second_save_creates_version_2_not_overwrite():
    save_dataset("test_ds", make_df(3), category="raw", source="unit_test")
    v2 = save_dataset("test_ds", make_df(5), category="raw", source="unit_test")
    assert v2 == 2

    v1_data = load_dataset("raw", "test_ds", version=1)
    v2_data = load_dataset("raw", "test_ds", version=2)
    assert len(v1_data) == 3
    assert len(v2_data) == 5


def test_load_latest_gets_highest_version():
    save_dataset("test_ds", make_df(3), category="raw", source="unit_test")
    save_dataset("test_ds", make_df(5), category="raw", source="unit_test")
    save_dataset("test_ds", make_df(7), category="raw", source="unit_test")

    latest = load_dataset("raw", "test_ds")  # default version="latest"
    assert len(latest) == 7


def test_data_values_round_trip_accurately():
    df = make_df(3, start_price=42.5)
    save_dataset("test_ds", df, category="raw", source="unit_test")
    loaded = load_dataset("raw", "test_ds")
    assert loaded["close"].iloc[0] == 42.5
    assert loaded["close"].iloc[-1] == 44.5


def test_manifest_records_correct_metadata():
    save_dataset(
        "test_ds", make_df(4), category="raw", source="hansika/historical_downloader",
        metadata={"start": "2024-01-01", "end": "2024-01-02", "gaps": ["2024-01-01T12:00"]},
    )
    manifest = get_manifest("raw", "test_ds")
    assert manifest["row_count"] == 4
    assert manifest["category"] == "raw"
    assert manifest["source"] == "hansika/historical_downloader"
    assert manifest["version"] == 1
    assert manifest["metadata"]["gaps"] == ["2024-01-01T12:00"]
    assert "checksum" in manifest
    assert "created_at" in manifest


def test_different_data_produces_different_checksums():
    save_dataset("test_ds", make_df(3, start_price=100.0), category="raw", source="unit_test")
    save_dataset("test_ds", make_df(3, start_price=200.0), category="raw", source="unit_test")

    m1 = get_manifest("raw", "test_ds", version=1)
    m2 = get_manifest("raw", "test_ds", version=2)
    assert m1["checksum"] != m2["checksum"]


def test_list_versions_returns_all_in_order():
    save_dataset("test_ds", make_df(3), category="raw", source="unit_test")
    save_dataset("test_ds", make_df(5), category="raw", source="unit_test")

    versions = list_versions("raw", "test_ds")
    assert len(versions) == 2
    assert versions[0]["version"] == 1
    assert versions[1]["version"] == 2


def test_list_datasets_returns_all_saved_names():
    save_dataset("dataset_a", make_df(), category="raw", source="unit_test")
    save_dataset("dataset_b", make_df(), category="raw", source="unit_test")

    assert sorted(list_datasets("raw")) == ["dataset_a", "dataset_b"]


def test_raw_and_processed_categories_stay_separate():
    """Same dataset name, different category — must not collide."""
    save_dataset("btcusdt_1m", make_df(3), category="raw", source="hansika/historical_downloader")
    save_dataset("btcusdt_1m", make_df(9), category="processed", source="gauri/feature_engine")

    raw = load_dataset("raw", "btcusdt_1m")
    processed = load_dataset("processed", "btcusdt_1m")
    assert len(raw) == 3
    assert len(processed) == 9

    assert list_datasets("raw") == ["btcusdt_1m"]
    assert list_datasets("processed") == ["btcusdt_1m"]


def test_version_collision_does_not_overwrite_existing_data():
    """
    Regression test for a real race condition found in review:
    _next_version() reads the directory, then a separate mkdir() call
    creates it — two concurrent saves could both compute the same
    "next" version. Simulates this by manually creating a version
    directory (as a "concurrent writer" would have) BEFORE calling
    save_dataset(), and confirms save_dataset() detects the collision,
    moves to the next version instead, and never touches the
    pre-existing data.
    """
    from research.storage import _dataset_dir

    collision_dir = _dataset_dir("raw", "race_test") / "v1"
    collision_dir.mkdir(parents=True)
    (collision_dir / "data.parquet").write_bytes(b"someone else's data, already here")

    version = save_dataset("race_test", make_df(3), category="raw", source="unit_test")

    assert version == 2, "should have skipped past the already-claimed v1"
    assert (collision_dir / "data.parquet").read_bytes() == b"someone else's data, already here", \
        "pre-existing v1 data must be completely untouched"

    loaded = load_dataset("raw", "race_test", version=2)
    assert len(loaded) == 3


def test_save_dataset_raises_clearly_if_retries_exhausted():
    """
    If _next_version() keeps returning an already-taken number on every
    single attempt (pathological sustained contention), save_dataset()
    should fail loudly after max_retries rather than retry forever or
    silently overwrite. Forced with mocking, since the real
    _next_version() re-reads directory state each attempt and would
    naturally find a free slot after one collision — this test is
    specifically about the "what if it somehow never finds one" case.
    """
    from unittest.mock import patch

    from research.storage import _dataset_dir

    # Pre-create v1 so every mocked "_next_version() -> 1" attempt collides.
    existing = _dataset_dir("raw", "exhausted_test") / "v1"
    existing.mkdir(parents=True)
    (existing / "data.parquet").write_bytes(b"placeholder")

    with patch("research.storage._next_version", return_value=1):
        with pytest.raises(RuntimeError, match="after 3 attempts"):
            save_dataset("exhausted_test", make_df(), category="raw", source="unit_test", max_retries=3)


def test_empty_dataframe_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        save_dataset("test_ds", pd.DataFrame(), category="raw", source="unit_test")


def test_loading_nonexistent_dataset_raises_clearly():
    with pytest.raises(FileNotFoundError, match="test_ds"):
        load_dataset("raw", "test_ds")


def test_loading_nonexistent_version_raises_clearly():
    save_dataset("test_ds", make_df(), category="raw", source="unit_test")
    with pytest.raises(FileNotFoundError, match="version 99"):
        load_dataset("raw", "test_ds", version=99)


def test_list_versions_on_empty_dataset_returns_empty_list():
    assert list_versions("raw", "never_saved") == []


def test_list_datasets_on_empty_store_returns_empty_list():
    assert list_datasets("raw") == []