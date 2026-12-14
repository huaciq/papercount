"""Run the bright-line detector for stacked nail carrier films."""
from dataclasses import replace

from ...contracts import PipelineExecution, PreparedFrame
from ...film_counter import process_films


class NailFilmPipeline:
    pipeline_id = 'nail_films_v2'

    def run(self, frame, recipe):
        config = recipe.to_counter_config()
        if not frame.auto_quarter_turn and config.film_orientation == 'auto':
            # A manually oriented frame has horizontal layer boundaries.
            config = replace(config, film_orientation='horizontal')
        result = process_films(frame.image, config)
        # The detector maps its working coordinates back to the supplied frame.
        return PipelineExecution(result, PreparedFrame(frame.image))
