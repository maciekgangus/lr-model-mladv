"""Orchestration of the inpainting-based text-replacement augmentation pipeline
.

Per image: detect text quads → build (erase-all) mask → inpaint background →
for each sampled quad: sample a sentence in a target language, pick a font for
its script, render (print or handwriting mode) into the quad via homography →
save augmented image + render mask + metadata jsonl.

CLI:
    uv run python -m lr_model.augment.pipeline \
        --input <img|dir> --target-langs pl,de --out experiments/augmentation-examples \
        --limit 20
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from lr_model.augment.detect import DetectionBackend, MockBackend, get_detector
from lr_model.augment.handwriting import HandwritingStyle, render_handwriting_layer
from lr_model.augment.inpaint import (
    InpaintBackend,
    build_mask,
    estimate_background,
    get_inpainter,
)
from lr_model.augment.render import (
    FontPool,
    guess_script,
    quad_size,
    render_into_quad,
    render_text_layer,
    sample_ink_color,
)
from lr_model.augment.sentences import SentenceCorpus

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


@dataclass
class PipelineConfig:
    """Config schema for the augmentation pipeline (YAML-serializable)."""

    input: str = ""
    out: str = "experiments/augmentation-examples"
    # output file stem; default = input file stem (collides across sources with
    # equal file names — batch runners should pass a unique stem)
    out_stem: str | None = None
    target_langs: list[str] = field(default_factory=lambda: ["pl", "de"])
    limit: int = 20
    detector: str = "auto"  # auto | paddleocr | mock
    inpainter: str = "telea"  # telea | lama | iopaint | sd-inpaint
    erase_all: bool = True  # mask ALL quads (Type-R style), not just replaced ones
    max_quads_per_image: int = 4
    min_quad_area: int = 800  # ignore sliver quads (too small to render into)
    handwriting_prob: float = 0.5  # fraction of quads rendered in handwriting mode
    shadow_prob: float = 0.3
    min_chars: int = 10
    max_chars: int = 60
    seed: int = 0
    corpora: str = "data/corpora"
    font_dirs: list[str] = field(default_factory=lambda: ["assets/fonts", "data/fonts"])
    dilate: int = 6
    feather: int = 9
    # when the text mask covers at least this fraction of the image (line/word
    # crops), inpainting has no context -> morphological background estimate
    bg_fill_coverage: float = 0.35
    inpaint_radius: int = 4
    handwriting: dict = field(default_factory=lambda: asdict(HandwritingStyle()))

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> PipelineConfig:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        data.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)


def _iter_images(input_path: str) -> list[Path]:
    p = Path(input_path)
    if p.is_file():
        return [p]
    return sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)


def process_image(
    image_path: str | Path,
    cfg: PipelineConfig,
    detector: DetectionBackend,
    inpainter: InpaintBackend,
    corpus: SentenceCorpus,
    font_pool: FontPool,
    rng: np.random.Generator,
) -> list[dict]:
    """Run the full pipeline on one image; returns one metadata record per
    replaced quad (empty list when no quads were detected)."""
    image_path = Path(image_path)
    img = cv2.imread(str(image_path))
    if img is None:
        return [{"source_image": str(image_path), "status": "unreadable"}]
    quads = detector.detect(img)
    if not quads and detector.name == "mock":
        # dark background with light text — retry with inverted threshold
        quads = MockBackend(invert=True).detect(img)
    base = {
        "source_image": str(image_path),
        "detector": detector.name,
        "inpainter": inpainter.name,
        "image_shape": list(img.shape),
        "n_quads": len(quads),
    }
    if not quads:
        return [{**base, "status": "no_quads"}]

    all_quads = quads  # erase-all must also wipe slivers we will not render into,
    # otherwise small source-language text survives under the target label
    quads = [q for q in quads if q.area >= cfg.min_quad_area and q.height >= 10]
    if not quads:
        return [{**base, "status": "no_usable_quads"}]
    if len(quads) > cfg.max_quads_per_image:
        idx = rng.choice(len(quads), size=cfg.max_quads_per_image, replace=False)
        selected = [quads[i] for i in sorted(int(i) for i in idx)]
    else:
        selected = quads

    mask_targets = all_quads if cfg.erase_all else selected
    mask = build_mask(img.shape, mask_targets, dilate=cfg.dilate, feather=cfg.feather)
    coverage = float((mask > 0.5).mean())
    if coverage >= cfg.bg_fill_coverage:
        # line/word crop: the image is essentially all text — clean the whole
        # image (partially visible neighbour lines are often not detected)
        cleaned = estimate_background(img)
    else:
        cleaned = inpainter.inpaint(img, mask)

    out_img = cleaned.copy()
    render_mask = np.zeros(img.shape[:2], dtype=np.uint8)
    records: list[dict] = []
    style = HandwritingStyle(**{k: v for k, v in cfg.handwriting.items() if k != "extra"})
    for qi, quad in enumerate(selected):
        lang = cfg.target_langs[int(rng.integers(len(cfg.target_langs)))]
        # shorter sentences for narrow quads so the font does not shrink to nothing
        max_chars = max(cfg.min_chars, min(cfg.max_chars, int(quad.width / 4)))
        try:
            text = corpus.sample(
                lang,
                rng=random.Random(int(rng.integers(1 << 31))),
                min_chars=cfg.min_chars,
                max_chars=max_chars,
            )
        except KeyError as e:
            records.append(
                {**base, "quad_index": qi, "quad": quad.to_list(), "status": f"error: {e}"}
            )
            continue
        script = guess_script(text)
        font = font_pool.for_script(script, rng, text=text)
        if font is None:  # no font has all glyphs -> tofu boxes; skip this quad
            records.append(
                {
                    **base,
                    "quad_index": qi,
                    "quad": quad.to_list(),
                    "status": "error: no font covers text",
                }
            )
            continue
        w, h = quad_size(quad)
        ink = sample_ink_color(cleaned, quad, rng)
        hw = bool(rng.random() < cfg.handwriting_prob)
        if hw:
            layer = render_handwriting_layer(
                text, str(font.path), w, h, ink, lang=lang, style=style, rng=rng
            )
            mode = "handwriting"
        else:
            layer = render_text_layer(text, font.path, w, h, ink, lang=lang)
            mode = "print"
        shadow = bool(rng.random() < cfg.shadow_prob)
        out_img, m = render_into_quad(out_img, quad, layer, shadow=shadow)
        render_mask = cv2.bitwise_or(render_mask, m)
        records.append(
            {
                **base,
                "quad_index": qi,
                "quad": quad.to_list(),
                "old_text": quad.text,
                "new_text": text,
                "lang": lang,
                "script": script,
                "font": font.name,
                "font_path": str(font.path),
                "mode": mode,
                "shadow": shadow,
                "ink_bgr": list(ink),
                "params": {
                    "erase_all": cfg.erase_all,
                    "dilate": cfg.dilate,
                    "feather": cfg.feather,
                    "handwriting": style.__dict__ if hw else None,
                },
                "status": "ok",
            }
        )

    stem = cfg.out_stem or image_path.stem
    out_dir = Path(cfg.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_image = out_dir / f"{stem}_aug.png"
    mask_image = out_dir / f"{stem}_mask.png"
    cv2.imwrite(str(out_image), out_img)
    cv2.imwrite(str(mask_image), render_mask)
    for r in records:
        r["out_image"] = str(out_image)
        r["mask_image"] = str(mask_image)
    return records


def run(cfg: PipelineConfig) -> dict:
    """Run the pipeline over ``cfg.input`` (file or dir), up to ``cfg.limit``
    images. Writes ``<out>/metadata.jsonl`` and ``<out>/run_config.json``."""
    out_dir = Path(cfg.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_config.json").write_text(json.dumps(cfg.to_dict(), indent=2, default=str))

    detector = get_detector(cfg.detector)
    inpainter = (
        get_inpainter(cfg.inpainter, radius=cfg.inpaint_radius)
        if cfg.inpainter == "telea"
        else get_inpainter(cfg.inpainter)
    )
    corpus = SentenceCorpus(cfg.corpora)
    font_pool = FontPool(cfg.font_dirs)
    rng = np.random.default_rng(cfg.seed)

    images = _iter_images(cfg.input)[: cfg.limit]
    n_records = 0
    with (out_dir / "metadata.jsonl").open("w", encoding="utf-8") as mf:
        for img_path in images:
            records = process_image(img_path, cfg, detector, inpainter, corpus, font_pool, rng)
            for r in records:
                mf.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            n_records += len(records)
    return {
        "images": len(images),
        "records": n_records,
        "out": str(out_dir),
        "detector": detector.name,
        "inpainter": inpainter.name,
        "fonts": len(font_pool),
        "langs": corpus.langs(),
    }


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lr_model.augment.pipeline",
        description="Inpainting-based text-replacement augmentation.",
    )
    p.add_argument("--input", required=True, help="image file or directory of images")
    p.add_argument("--target-langs", default="pl,de", help="comma-separated ISO 639-1 codes")
    p.add_argument("--out", default="experiments/augmentation-examples")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--detector", default="auto", choices=["auto", "paddleocr", "mock"])
    p.add_argument(
        "--inpainter", default="telea", choices=["telea", "lama", "iopaint", "sd-inpaint"]
    )
    p.add_argument(
        "--mode",
        default="mixed",
        choices=["mixed", "print", "handwriting"],
        help="mixed = handwriting_prob decides per quad",
    )
    p.add_argument("--handwriting-prob", type=float, default=0.5)
    p.add_argument("--erase-all", type=int, default=1)
    p.add_argument("--max-quads-per-image", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--corpora", default="data/corpora")
    p.add_argument("--fonts", default="assets/fonts,data/fonts", help="comma-separated font dirs")
    p.add_argument("--config", default=None, help="optional YAML config (CLI flags override)")
    return p


def main(argv: list[str] | None = None) -> dict:
    args = build_argparser().parse_args(argv)
    overrides = {
        "input": args.input,
        "out": args.out,
        "target_langs": [s.strip() for s in args.target_langs.split(",") if s.strip()],
        "limit": args.limit,
        "detector": args.detector,
        "inpainter": args.inpainter,
        "erase_all": bool(args.erase_all),
        "max_quads_per_image": args.max_quads_per_image,
        "handwriting_prob": (
            1.0
            if args.mode == "handwriting"
            else 0.0
            if args.mode == "print"
            else args.handwriting_prob
        ),
        "seed": args.seed,
        "corpora": args.corpora,
        "font_dirs": [s.strip() for s in args.fonts.split(",") if s.strip()],
    }
    if args.config:
        cfg = PipelineConfig.from_yaml(args.config, **overrides)
    else:
        cfg = PipelineConfig(**overrides)
    summary = run(cfg)
    print(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    main()
