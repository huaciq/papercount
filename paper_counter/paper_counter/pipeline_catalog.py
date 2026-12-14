"""Material pipelines bundled with the full application."""
from .registry import PipelineSpec, generic_regions_spec


def builtin_pipeline_specs():
    from .pipelines.nail_film.pipeline import NailFilmPipeline
    from .pipelines.nail_film.parameters import NailFilmParameters
    from .pipelines.corrugated_body.pipeline_v2 import CorrugatedBodyV2Pipeline
    from .pipelines.corrugated_body.parameters_v2 import CorrugatedV2Parameters
    from .pipelines.tracks_existing.pipeline import ExistingTracksPipeline
    from .pipelines.tracks_existing.parameters import TracksParameters
    from .pipelines.corrugated_projection.pipeline import CorrugatedProjectionPipeline
    from .pipelines.corrugated_projection.parameters import ProjectionParameters

    return (
        generic_regions_spec(),
        PipelineSpec('nail_films_v2', NailFilmPipeline, NailFilmParameters, ('nail_film',), ('film',), 'films'),
        PipelineSpec('corrugated_body_v2',CorrugatedBodyV2Pipeline,CorrugatedV2Parameters,('corrugated',),('board',),'regions'),
        PipelineSpec('tracks_existing_v1',ExistingTracksPipeline,TracksParameters,('generic_layers',),('paper_edge',),'tracks'),
        PipelineSpec('corrugated_wave_projection_v1',CorrugatedProjectionPipeline,ProjectionParameters,('corrugated',),('board',),'projection'),
    )
