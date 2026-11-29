"""Pipeline augmentacji: detekcja OCR -> inpainting -> render tekstu.

Moduły:
- :mod:`lr_model.augment.detect` — detekcja regionów tekstu (PaddleOCR / mock),
- :mod:`lr_model.augment.inpaint` — maski + inpainting (Telea / LaMa / SD),
- :mod:`lr_model.augment.render` — render tekstu w quad przez homografię,
- :mod:`lr_model.augment.handwriting` — symulacja pisma odręcznego,
- :mod:`lr_model.augment.sentences` — korpusy zdań per język (Tatoeba/UDHR),
- :mod:`lr_model.augment.pipeline` — orkiestracja + CLI,
- :mod:`lr_model.augment.validate` — walidacja (strukturalna + OCR round-trip).
"""

from lr_model.augment.detect import MockBackend, PaddleOCRBackend, Quad, get_detector
from lr_model.augment.inpaint import TeleaBackend, build_mask, get_inpainter
from lr_model.augment.pipeline import PipelineConfig, process_image, run
from lr_model.augment.render import FontPool, guess_script, render_into_quad, render_text_layer
from lr_model.augment.sentences import SentenceCorpus
from lr_model.augment.validate import validate_dir, validate_record

__all__ = [
    "MockBackend",
    "PaddleOCRBackend",
    "Quad",
    "get_detector",
    "TeleaBackend",
    "build_mask",
    "get_inpainter",
    "PipelineConfig",
    "process_image",
    "run",
    "FontPool",
    "guess_script",
    "render_into_quad",
    "render_text_layer",
    "SentenceCorpus",
    "validate_dir",
    "validate_record",
]
