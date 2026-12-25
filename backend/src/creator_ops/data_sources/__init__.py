"""Data source ingestion, ETL, repositories, and multi-source routing (KuaiRec + Platform)."""

from __future__ import annotations

from .kuairec_download import (
    KUAIREC_CITATION,
    KUAIREC_LICENSE,
    KUAIREC_ZENODO_RECORD,
    ensure_kuairec_raw,
)
from .kuairec_etl import (
    COLLECT_AVAILABLE_FROM,
    KUAIREC_DATA_VERSION,
    load_clean_caption_category,
    run_kuairec_etl,
    verify_kuairec_quality,
)
from .kuairec_repo import KuaiRecRepository
from .kuairec_schema import (
    ensure_kuairec_indexes_and_views,
    ensure_kuairec_schema,
    open_kuairec_db,
)
from .router import DataSourceRouter, ResolvedCreatorContext

__all__ = [
    "COLLECT_AVAILABLE_FROM",
    "KUAIREC_CITATION",
    "KUAIREC_DATA_VERSION",
    "KUAIREC_LICENSE",
    "KUAIREC_ZENODO_RECORD",
    "DataSourceRouter",
    "KuaiRecRepository",
    "ResolvedCreatorContext",
    "ensure_kuairec_indexes_and_views",
    "ensure_kuairec_raw",
    "ensure_kuairec_schema",
    "load_clean_caption_category",
    "open_kuairec_db",
    "run_kuairec_etl",
    "verify_kuairec_quality",
]
