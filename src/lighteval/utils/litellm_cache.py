"""Compatibility helper for litellm cache backends.

litellm removed the disk cache backend in 1.119.0 (BerriAI/litellm#48114),
including the ``DISK`` enum member and the ``caching`` install extra. Keep the
old behaviour on versions that still support it and fall back to litellm's
in-memory default otherwise.
"""


def disk_cache_type(cache_type_enum):
    """Return ``DISK`` when available, otherwise ``LOCAL``.

    Args:
        cache_type_enum: The ``LiteLLMCacheType`` enum from the installed
            litellm version.

    Returns:
        The enum member to pass to ``litellm.caching.Cache(type=...)``.
    """
    return getattr(cache_type_enum, "DISK", cache_type_enum.LOCAL)
