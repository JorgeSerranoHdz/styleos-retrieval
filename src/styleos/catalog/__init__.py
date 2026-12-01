"""Revision-pinned H&M catalogue boundary and canonical product contracts."""

from styleos.catalog.contracts import CanonicalCatalog, CanonicalProduct
from styleos.catalog.hm import HmCatalogConfig, build_hm_catalog

__all__ = [
    "CanonicalCatalog",
    "CanonicalProduct",
    "HmCatalogConfig",
    "build_hm_catalog",
]
