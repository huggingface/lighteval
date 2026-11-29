from enum import Enum

from lighteval.utils.litellm_cache import disk_cache_type


class OldCacheTypes(Enum):
    LOCAL = "local"
    DISK = "disk"


class NewCacheTypes(Enum):
    LOCAL = "local"


def test_uses_disk_cache_when_litellm_still_provides_it():
    assert disk_cache_type(OldCacheTypes) is OldCacheTypes.DISK


def test_falls_back_to_local_when_disk_cache_was_removed():
    assert disk_cache_type(NewCacheTypes) is NewCacheTypes.LOCAL
