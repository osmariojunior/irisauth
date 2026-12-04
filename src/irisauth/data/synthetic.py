"""Gerador procedural de imagens de olho "tipo íris NIR" para o perfil de fumaça.

ATENÇÃO: as imagens geradas aqui NÃO são dados do CASIA nem íris reais. Servem
apenas para exercitar o encanamento (índice, partições, pares, treino, baseline,
métricas, MVP) enquanto o pacote oficial não está disponível. Nenhum número
obtido com elas pode ser apresentado como resultado experimental.

O layout é idêntico ao oficial, dentro de ``paths.raw`` do perfil de fumaça:
    CASIA-Iris-Thousand/YYY/E/S5YYYENN.jpg   (640x480, NN a partir de 00)
    CASIA-Iris-Interval/YYY/E/S1YYYENN.jpg   (320x280, NN a partir de 01)
    CASIA-Iris-Lamp/YYY/E/S2YYYENN.jpg       (640x480, NN a partir de 01)
    CASIA-Iris-Syn/YYY/S6YYYSNN.jpg          (640x480, NN a partir de 00)

Cada classe (olho de um indivíduo) tem uma textura de íris estável, semeada pelo
identificador da classe, definida em coordenadas polares. Cada imagem aplica
variação intraclasse: dilatação da pupila, deslocamento, escala e rotação
pequenos, oclusão por pálpebras e cílios, iluminação, desfoque, ruído e reflexos
especulares. O olho é desenhado de forma plausível (pupila escura, anel de íris
texturizado, esclera clara, pálpebras, pele) para que um segmentador tenha chance.

Uso:
    python -m irisauth.data.synthetic --config configs/smoke.yaml [--force]
"""
from __future__ import annotations

import argparse
import logging
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from irisauth.config import add_config_argument, cli_errors, load_config, setup_logging
from irisauth.data import layout
from irisauth.data.index import IMAGE_EXTENSIONS, SENSOR_CODES, SYNTHETIC_MARKER, is_synthetic_dir

log = logging.getLogger(__name__)

TEX_R, TEX_T = 64, 512  # resolução da textura polar (raio x ângulo)
JPEG_COMMENT = "DADOS SINTETICOS (irisauth.data.synthetic) - NAO e imagem do CASIA-IrisV4"
MARKER_TEXT = """DADOS SINTETICOS - NAO SAO IMAGENS DO CASIA-IrisV4

Esta pasta foi gerada por `python -m irisauth.data.synthetic` (perfil de fumaça).
As imagens são desenhos procedurais de olhos, com o MESMO layout e a mesma
nomenclatura do CASIA-IrisV4 apenas para testar o encanamento do projeto.

- Não são íris reais nem dados do CASIA.
- Nenhum número obtido com estas imagens é resultado experimental.
- Os dados reais devem ser colocados em data/raw (ver data/README.md).
"""
# Índice da primeira imagem de cada classe, como nos subconjuntos oficiais.
FIRST_IMAGE_INDEX = {"thousand": 0, "interval": 1, "lamp": 1, "syn": 0}


def _rng(seed: int, *keys: object) -> np.random.Generator:
    """Gerador determinístico a partir da semente global e de chaves (texto ou inteiro)."""
    entropy = [int(seed)]
    for key in keys:
        entropy.append(int(key) if isinstance(key, (int, np.integer)) else zlib.crc32(str(key).encode("utf-8")))
    return np.random.default_rng(np.random.SeedSequence(entropy))


def _blur_polar(tex: np.ndarray, sigma_r: float, sigma_t: float) -> np.ndarray:
    """Desfoque gaussiano com continuidade circular no eixo angular."""
    pad = int(4 * sigma_t) + 1
    wrapped = np.concatenate([tex[:, -pad:], tex, tex[:, :pad]], axis=1)
    blurred = cv2.GaussianBlur(wrapped, (0, 0), sigmaX=sigma_t, sigmaY=max(sigma_r, 1e-3),
                               borderType=cv2.BORDER_REFLECT)
    return blurred[:, pad:-pad]


def _unit(tex: np.ndarray) -> np.ndarray:
    return (tex - tex.mean()) / (tex.std() + 1e-6)


def class_texture(rng: np.random.Generator) -> np.ndarray:
    """Textura polar estável de uma classe: float32 ``(TEX_R, TEX_T)``, média 0 e desvio ~1.

    Combina estrias radiais, criptas (manchas escuras), colarete e sulcos de
    contração, com pesos sorteados por classe.
    """
    noise = lambda: rng.standard_normal((TEX_R, TEX_T)).astype(np.float32)  # noqa: E731
    radius = np.linspace(0.0, 1.0, TEX_R, dtype=np.float32)[:, None]
    angle = np.linspace(0.0, 2 * np.pi, TEX_T, endpoint=False, dtype=np.float32)[None, :]

    streaks_fine = _unit(_blur_polar(noise(), sigma_r=10.0, sigma_t=1.2))
    streaks_coarse = _unit(_blur_polar(noise(), sigma_r=14.0, sigma_t=4.0))
    blobs = _unit(_blur_polar(noise(), sigma_r=3.0, sigma_t=7.0))
    crypts = -np.clip(blobs - 0.9, 0.0, None) * 2.5
    patches = _unit(_blur_polar(noise(), sigma_r=9.0, sigma_t=28.0))

    # Colarete: anel ondulado próximo à pupila, com zona pupilar mais clara.
    wiggle = _unit(_blur_polar(rng.standard_normal((1, TEX_T)).astype(np.float32).repeat(TEX_R, 0), 0.0, 9.0))
    collarette_r = rng.uniform(0.25, 0.4) + 0.035 * wiggle
    collarette = np.exp(-((radius - collarette_r) / 0.035) ** 2)
    pupillary_zone = 1.0 / (1.0 + np.exp((radius - collarette_r) / 0.03))

    # Sulcos de contração: arcos concêntricos na parte externa.
    n_furrows = rng.integers(2, 5)
    phase = rng.uniform(0, 2 * np.pi) + 0.6 * np.sin(angle * rng.integers(1, 4) + rng.uniform(0, 2 * np.pi))
    furrows = np.sin(radius * np.pi * 2 * n_furrows + phase) * np.clip((radius - 0.5) * 2, 0, 1)

    weights = rng.uniform([0.8, 0.5, 0.5, 0.6, 0.3, 0.2, 0.15], [1.2, 0.9, 1.0, 1.0, 0.6, 0.5, 0.4])
    tex = (
        weights[0] * streaks_fine
        + weights[1] * streaks_coarse
        + weights[2] * crypts
        + weights[3] * patches
        + weights[4] * collarette
        + weights[5] * pupillary_zone
        + weights[6] * furrows
    )
    return _unit(tex).astype(np.float32)


def subject_traits(rng: np.random.Generator) -> dict:
    """Características compartilhadas pelos dois olhos de um indivíduo."""
    return {
        "iris_scale": rng.uniform(0.92, 1.08),
        "iris_tone": rng.uniform(85.0, 125.0),
        "sclera_tone": rng.uniform(185.0, 220.0),
        "skin_tone": rng.uniform(135.0, 170.0),
        "lid_up": rng.uniform(0.70, 1.00),
        "lid_low": rng.uniform(0.90, 1.15),
        "lash_density": rng.uniform(0.5, 1.0),
    }


def class_traits(rng: np.random.Generator) -> dict:
    """Características próprias de uma classe (um olho)."""
    return {
        "pupil_ratio": rng.uniform(0.30, 0.42),
        "contrast": rng.uniform(26.0, 40.0),
        "tilt": rng.uniform(-0.06, 0.06),
        "offset_x": rng.uniform(-0.04, 0.04),
        "offset_y": rng.uniform(-0.04, 0.04),
    }


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def render_eye(
    texture: np.ndarray,
    subject: dict,
    klass: dict,
    rng: np.random.Generator,
    width: int,
    height: int,
    base_radius: float,
    dilation_sigma: float = 0.035,
    mirror: bool = False,
) -> np.ndarray:
    """Desenha uma imagem uint8 ``(height, width)`` de um olho com a textura dada.

    Args:
        texture: textura polar da classe (``class_texture``).
        subject, klass: características estáveis do indivíduo e da classe.
        rng: gerador da imagem (define a variação intraclasse).
        base_radius: raio nominal da íris em pixels.
        dilation_sigma: desvio da razão pupila/íris entre imagens (maior no "Lamp").
        mirror: espelha a geometria (olho direito).
    """
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    # ---- variação intraclasse -------------------------------------------------
    ri = base_radius * subject["iris_scale"] * rng.uniform(0.95, 1.05)
    cx = width * (0.5 + klass["offset_x"] + rng.normal(0, 0.03))
    cy = height * (0.5 + klass["offset_y"] + rng.normal(0, 0.03))
    ratio = float(np.clip(klass["pupil_ratio"] + rng.normal(0, dilation_sigma), 0.20, 0.62))
    rp = ri * ratio
    rotation = np.deg2rad(rng.normal(0, 2.5))
    pcx = cx + rng.normal(0, 0.02) * ri
    pcy = cy + rng.normal(0, 0.02) * ri
    tilt = (-klass["tilt"] if mirror else klass["tilt"]) + rng.normal(0, 0.02)
    lid_up = ri * float(np.clip(subject["lid_up"] + rng.normal(0, 0.10), 0.45, 1.25))
    lid_low = ri * float(np.clip(subject["lid_low"] + rng.normal(0, 0.06), 0.75, 1.30))
    half_width = ri * rng.uniform(2.2, 2.5)

    dx, dy = xx - cx, yy - cy
    r = np.hypot(dx, dy)
    rp_dist = np.hypot(xx - pcx, yy - pcy)
    theta = np.arctan2(dy, dx)
    if mirror:
        theta = np.pi - theta
    theta = np.mod(theta + rotation, 2 * np.pi)

    # ---- íris: "rubber sheet" com leve não linearidade pela dilatação ------------
    rn = np.clip((r - rp) / max(ri - rp, 1.0), 0.0, 1.0)
    gamma = 1.0 + 1.2 * (ratio - klass["pupil_ratio"])
    rn_tex = rn ** gamma
    tex_ext = np.concatenate([texture, texture[:, :1]], axis=1)
    map_x = (theta / (2 * np.pi) * TEX_T).astype(np.float32)
    map_y = (rn_tex * (TEX_R - 1)).astype(np.float32)
    tex_val = cv2.remap(tex_ext, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    iris = subject["iris_tone"] + klass["contrast"] * tex_val - 28.0 * rn ** 5 - 10.0 * (1 - rn) ** 6

    # ---- esclera, pupila e pele --------------------------------------------------
    sclera = subject["sclera_tone"] - 45.0 * np.clip(np.abs(dx) / half_width, 0, 1.5) ** 2
    sclera = sclera - 14.0 * np.exp(-((r - ri) / (0.10 * ri)) ** 2)
    pupil_level = rng.uniform(14.0, 30.0)
    low = cv2.resize(
        rng.standard_normal((max(2, height // 40), max(2, width // 40))).astype(np.float32),
        (width, height), interpolation=cv2.INTER_CUBIC,
    )
    skin = subject["skin_tone"] + 9.0 * low + 14.0 * (dy / height)

    edge = 1.3  # largura (px) das transições suaves
    in_iris = _sigmoid((ri - r) / edge)
    in_pupil = _sigmoid((rp - rp_dist) / edge)
    eyeball = sclera * (1 - in_iris) + iris * in_iris
    eyeball = eyeball * (1 - in_pupil) + pupil_level * in_pupil

    # ---- abertura palpebral (duas parábolas) -------------------------------------
    u = dx / half_width
    arch = 1.0 - u ** 2
    y_up = cy - lid_up * arch + tilt * dx
    y_low = cy + lid_low * arch + tilt * dx
    opening = _sigmoid((yy - y_up) / 1.5) * _sigmoid((y_low - yy) / 1.5) * _sigmoid(arch * half_width / 2.0)
    # sombra da pálpebra superior sobre o globo e linha dos cílios
    eyeball = eyeball - 30.0 * np.exp(-np.clip(yy - y_up, 0, None) / (0.22 * ri))
    img = eyeball * opening + skin * (1 - opening)
    img = img - 55.0 * np.exp(-((yy - y_up) / 3.0) ** 2) * (np.abs(u) < 1.0)
    img = img - 25.0 * np.exp(-((yy - y_low) / 2.5) ** 2) * (np.abs(u) < 1.0)
    # dobra da pálpebra superior
    img = img - 18.0 * np.exp(-((yy - (y_up - 0.35 * ri)) / 4.0) ** 2) * (np.abs(u) < 1.1)

    # ---- cílios -------------------------------------------------------------------
    lashes = np.zeros((height, width), dtype=np.uint8)
    n_lashes = int(rng.integers(18, 46) * subject["lash_density"])
    for _ in range(n_lashes):
        lx = cx + rng.uniform(-1.7, 1.7) * ri
        lu = (lx - cx) / half_width
        ly = cy - lid_up * (1 - lu ** 2) + tilt * (lx - cx)
        length = rng.uniform(0.12, 0.42) * ri
        direction = rng.normal(0.0, 0.35) + 0.5 * lu
        end = (int(round(lx + length * np.sin(direction))), int(round(ly + length * np.cos(direction))))
        cv2.line(lashes, (int(round(lx)), int(round(ly))), end, int(rng.integers(120, 256)),
                 thickness=int(rng.integers(1, 3)), lineType=cv2.LINE_AA)
    lashes_f = cv2.GaussianBlur(lashes.astype(np.float32), (0, 0), 0.8) / 255.0
    img = img * (1 - 0.75 * lashes_f) + 25.0 * 0.75 * lashes_f

    # ---- reflexos especulares (LEDs NIR) -------------------------------------------
    for _ in range(int(rng.integers(1, 3))):
        sx = pcx + rng.uniform(-0.55, 0.55) * rp
        sy = pcy + rng.uniform(-0.55, 0.55) * rp
        sr = rng.uniform(2.5, 5.5) * (base_radius / 100.0)
        spot = np.exp(-(((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * sr ** 2)))
        img = img * (1 - spot) + 255.0 * spot

    # ---- iluminação, desfoque e ruído do sensor -------------------------------------
    gain = rng.uniform(0.90, 1.10) * (1.0 + rng.uniform(-0.12, 0.12) * (dx / width)
                                     + rng.uniform(-0.12, 0.12) * (dy / height))
    img = np.clip(img * gain, 0, 255)
    img = 255.0 * (img / 255.0) ** rng.uniform(0.88, 1.14)
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), rng.uniform(0.6, 1.5))
    img = img + rng.normal(0.0, rng.uniform(1.5, 4.0), size=img.shape).astype(np.float32)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _file_name(dataset: str, subject: str, eye: str, index: int) -> str:
    return f"S{SENSOR_CODES[dataset]}{subject}{eye}{index:02d}.jpg"


def _write_marker(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / SYNTHETIC_MARKER).write_text(MARKER_TEXT, encoding="utf-8")


def _contains_images(directory: Path) -> bool:
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            return True
    return False


def generate_dataset(
    raw_dir: Path,
    dataset: str,
    dirname: str,
    spec: dict,
    seed: int,
    jpeg_quality: int = 90,
    force: bool = False,
) -> dict:
    """Gera um subconjunto sintético com o layout oficial.

    Args:
        raw_dir: diretório ``paths.raw`` do perfil de fumaça.
        dataset: thousand, interval, lamp ou syn.
        dirname: nome do diretório do subconjunto.
        spec: ``{subjects|classes, first_subject, images_per_class, width, height}``.
        seed: semente global do gerador (``synthetic.seed``).
        force: regrava imagens existentes (por padrão elas são mantidas).

    Returns:
        dict com as contagens (``written``, ``skipped``, ``classes``, ``images``).

    Por segurança, recusa-se a escrever em um diretório que já contém imagens e
    não tem o marcador de dados sintéticos (poderia ser o CASIA real).
    """
    root = Path(raw_dir) / dirname
    if root.is_dir() and _contains_images(root) and not is_synthetic_dir(root):
        raise RuntimeError(
            f"{root} já contém imagens e não tem o marcador {SYNTHETIC_MARKER}: "
            "recusando gerar dados sintéticos sobre o que pode ser o CASIA real."
        )
    _write_marker(Path(raw_dir))
    _write_marker(root)

    width, height = int(spec["width"]), int(spec["height"])
    n_subjects = int(spec.get("subjects", spec.get("classes", 0)))
    first = int(spec.get("first_subject", 0))
    per_class = int(spec["images_per_class"])
    first_index = FIRST_IMAGE_INDEX[dataset]
    # Raio nominal da íris em pixels: ~100 px, como nos sensores do CASIA
    # (no Interval, 320x280, a íris ocupa quase todo o quadro).
    base_radius = 100.0 if dataset != "interval" else 98.0
    dilation_sigma = 0.09 if dataset == "lamp" else 0.035
    eyes = ["S"] if dataset == "syn" else ["L", "R"]

    written = skipped = 0
    for number in range(first, first + n_subjects):
        subject = f"{number:03d}"
        traits = subject_traits(_rng(seed, dataset, subject, "subject"))
        for eye in eyes:
            class_id = layout.make_class_id(dataset, subject, eye)
            folder = root / subject if dataset == "syn" else root / subject / eye
            targets = [folder / _file_name(dataset, subject, eye, first_index + k) for k in range(per_class)]
            if not force and all(t.is_file() for t in targets):
                skipped += len(targets)
                continue
            folder.mkdir(parents=True, exist_ok=True)
            class_rng = _rng(seed, class_id, "class")
            texture = class_texture(class_rng)
            klass = class_traits(class_rng)
            for k, target in enumerate(targets):
                if target.is_file() and not force:
                    skipped += 1
                    continue
                image = render_eye(
                    texture, traits, klass, _rng(seed, class_id, "image", k),
                    width=width, height=height, base_radius=base_radius,
                    dilation_sigma=dilation_sigma, mirror=(eye == "R"),
                )
                Image.fromarray(image).save(target, format="JPEG", quality=int(jpeg_quality), comment=JPEG_COMMENT)
                written += 1
    result = {
        "dataset": dataset,
        "directory": str(root),
        "classes": n_subjects * len(eyes),
        "images": n_subjects * len(eyes) * per_class,
        "written": written,
        "skipped": skipped,
    }
    log.info("sintético %s: %d imagens gravadas, %d já existentes (%s)", dataset, written, skipped, root)
    return result


def generate_all(cfg, force: bool = False, datasets: list[str] | None = None) -> dict[str, dict]:
    """Gera todos os subconjuntos sintéticos descritos em ``cfg.synthetic``.

    Só funciona em perfis que têm a seção ``synthetic`` (o perfil completo não tem).
    """
    if "synthetic" not in cfg:
        raise RuntimeError(
            f"o perfil {cfg.profile!r} não tem a seção 'synthetic': dados sintéticos só são gerados "
            "no perfil de fumaça (configs/smoke.yaml)."
        )
    spec = cfg.synthetic
    results: dict[str, dict] = {}
    for dataset in datasets or list(layout.DATASETS):
        if dataset not in spec:
            continue
        results[dataset] = generate_dataset(
            Path(cfg.paths.raw), dataset, cfg.datasets[dataset], dict(spec[dataset]),
            seed=int(spec.get("seed", 0)), jpeg_quality=int(spec.get("jpeg_quality", 90)), force=force,
        )
    return results


@cli_errors
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gera os dados SINTÉTICOS do perfil de fumaça (não são imagens do CASIA)."
    )
    add_config_argument(parser)
    parser.add_argument("--datasets", nargs="+", choices=layout.DATASETS, default=None,
                        help="subconjuntos a gerar (padrão: todos os da seção synthetic)")
    parser.add_argument("--force", action="store_true", help="regrava imagens existentes")
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    for dataset, result in generate_all(cfg, force=args.force, datasets=args.datasets).items():
        print(
            f"{dataset}: {result['images']} imagens em {result['classes']} classes "
            f"({result['written']} gravadas, {result['skipped']} já existentes) -> {result['directory']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
