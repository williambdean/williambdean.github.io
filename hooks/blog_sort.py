"""mkdocs hook: sort tags-plugin listings by git creation date, newest first.

The tags plugin's `listings_sort_by` needs a callable, and `!python/name:`
cannot load repo-local functions with mkdocs 1.6 + PyYAML 6 (the tag is
blocked outside UnsafeLoader). This hook sets the callable at on_config
time instead. Breaks loudly if the tags plugin config changes shape.
"""


def item_date(mapping) -> str:
    """Sort key: git creation date (ISO string) of the item's page."""
    meta = getattr(mapping.item, "meta", None) or {}
    return str(meta.get("git_creation_date_localized_raw_iso_date", ""))


def on_config(config):
    tags = config.plugins.get("tags") or config.plugins.get("material/tags")
    if tags is not None:
        tags.config.listings_sort_by = item_date
        tags.config.listings_sort_reverse = True
    return config
