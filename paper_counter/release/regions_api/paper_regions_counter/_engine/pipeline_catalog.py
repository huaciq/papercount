"""Material pipelines bundled with the standalone regions API."""
from .registry import generic_regions_spec


def builtin_pipeline_specs():
    return (generic_regions_spec(),)
