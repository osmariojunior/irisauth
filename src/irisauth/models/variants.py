"""Variantes do sistema A: treinos alternativos que reutilizam partições, pares e avaliação do E1.

Uma variante é um arquivo YAML com ``_base_`` apontando para UM perfil (``full.yaml`` ou
``smoke.yaml``), a chave de topo ``variant: <nome>`` (``[a-z0-9_]+``, igual ao nome do arquivo) e só
as seções que mudam (ver ``docs/variantes.md``). Onde ficam:

    configs/variants/<nome>.yaml            variante sobre o perfil completo
    configs/variants/<perfil>/<nome>.yaml   a mesma variante sobre outro perfil (ex.: smoke/)

Com ``cfg.variant`` definido, os ajudantes de ``irisauth.data.layout`` mandam todas as saídas do
sistema A para ``<artifacts>/e1_variantes/<nome>/fold<K>/`` e ``<results>/e1_variantes/<nome>/``; o
nome do sistema nos escores é o da variante. Partições, pares, iris codes e escores do open-iris
são os do perfil (não se duplicam). Por isso uma variante NÃO pode mudar as seções que os definem
nem a avaliação (``SHARED_SECTIONS``): ``check_variant_compatible`` recusa.

Uso:

    from irisauth.models.variants import load_variant_config
    cfg = load_variant_config("configs/full.yaml", "resnet50")      # = configs/variants/resnet50.yaml
    cfg = load_variant_config("configs/variants/resnet50.yaml")     # o próprio arquivo da variante
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

from irisauth.config import BASE_KEY, VARIANT_RE, load_config

__all__ = [
    "VARIANTS_DIRNAME", "SHARED_SECTIONS", "variant_config_path", "variant_base_profile", "available_variants",
    "load_variant_config", "check_variant_compatible",
]

VARIANTS_DIRNAME = "variants"
# Seções que a variante herda sem mudar: definem os dados, as partições, os pares, o sistema B e a
# avaliação compartilhados com o tratamento principal.
SHARED_SECTIONS: tuple[str, ...] = ("profile", "paths", "datasets", "protocol", "baseline", "synthetic", "e1")


def _read_raw(path: Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: a raiz do YAML deve ser um mapeamento")
    return data


def variant_base_profile(path: str | os.PathLike) -> Path:
    """Perfil sobre o qual o arquivo de variante ``path`` foi escrito (o ``_base_``, que deve ser único)."""
    path = Path(path).expanduser().resolve()
    data = _read_raw(path)
    base = data.get(BASE_KEY)
    if isinstance(base, list) and len(base) == 1:
        base = base[0]
    if not isinstance(base, (str, os.PathLike)):
        raise ValueError(f"{path}: uma variante declara _base_ apontando para um único perfil (full.yaml ou smoke.yaml)")
    base_path = Path(base).expanduser()
    if not base_path.is_absolute():
        base_path = path.parent / base_path
    return base_path.resolve()


def _candidates(profile_path: Path, name: str) -> list[Path]:
    root = profile_path.parent / VARIANTS_DIRNAME
    return [root / profile_path.stem / f"{name}.yaml", root / f"{name}.yaml"]


def variant_config_path(profile_path: str | os.PathLike, name: str) -> Path:
    """Arquivo da variante ``name`` escrito sobre o perfil ``profile_path``.

    Procura ``<dir do perfil>/variants/<perfil>/<name>.yaml`` e depois ``<dir do perfil>/variants/<name>.yaml``
    e fica com o primeiro cujo ``_base_`` é o perfil. ``FileNotFoundError`` se nenhum servir.
    """
    if not isinstance(name, str) or VARIANT_RE.fullmatch(name) is None:
        raise ValueError(f"nome de variante inválido: {name!r} (padrão [a-z0-9_]+)")
    profile_path = Path(profile_path).expanduser().resolve()
    tried = []
    for candidate in _candidates(profile_path, name):
        if not candidate.is_file():
            tried.append(f"{candidate} (não existe)")
            continue
        base = variant_base_profile(candidate)
        if base == profile_path:
            return candidate
        tried.append(f"{candidate} (_base_ = {base})")
    raise FileNotFoundError(
        f"variante {name!r} não encontrada para o perfil {profile_path}: " + "; ".join(tried)
        + ". Crie o arquivo com _base_ apontando para o perfil e variant: " + name + " (ver configs/variants/)"
    )


def available_variants(profile_path: str | os.PathLike) -> dict[str, Path]:
    """Variantes escritas sobre o perfil: ``{nome: arquivo}`` (só arquivos cujo ``_base_`` é o perfil)."""
    profile_path = Path(profile_path).expanduser().resolve()
    root = profile_path.parent / VARIANTS_DIRNAME
    found: dict[str, Path] = {}
    for directory in (root / profile_path.stem, root):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.yaml")):
            name = path.stem
            if name in found or VARIANT_RE.fullmatch(name) is None:
                continue
            try:
                if variant_base_profile(path) == profile_path and _read_raw(path).get("variant") == name:
                    found[name] = path
            except (OSError, ValueError, yaml.YAMLError):
                continue
    return found


def _section(cfg, key: str):
    value = cfg.get(key)
    return value.to_dict(stringify_paths=True) if hasattr(value, "to_dict") else value


def check_variant_compatible(cfg, base_cfg=None) -> None:
    """Confere que a variante só muda o treino do sistema A (``ValueError`` se não).

    * ``cfg.variant`` definido e igual ao nome do arquivo (``configs/variants/<nome>.yaml``);
    * as seções de ``SHARED_SECTIONS`` (perfil, caminhos, bases, protocolo, open-iris, gerador de
      fumaça e avaliação do E1) são idênticas às do perfil de base: a variante reutiliza partições,
      pares, iris codes e escores do open-iris do perfil.
    """
    name = cfg.get("variant")
    if name is None:
        raise ValueError(f"{cfg.config_path}: não é um arquivo de variante (falta a chave de topo variant)")
    path = Path(cfg.config_path)
    if path.stem != name:
        raise ValueError(f"{path}: variant = {name!r}, mas o arquivo se chama {path.name} (use {name}.yaml)")
    if base_cfg is None:
        base_cfg = load_config(variant_base_profile(path))
    if base_cfg.get("variant") is not None:
        raise ValueError(f"{path}: o _base_ de uma variante é um perfil, não outra variante ({base_cfg.config_path})")
    changed = [key for key in SHARED_SECTIONS if _section(cfg, key) != _section(base_cfg, key)]
    if changed:
        raise ValueError(
            f"{path}: a variante {name!r} muda {', '.join(changed)} em relação ao perfil {base_cfg.config_path}. Uma "
            "variante reutiliza partições, pares, escores do open-iris e a avaliação do E1; só pode mudar o treino do "
            "sistema A (model, train, arcface, preprocess, runtime). Ver configs/variants/"
        )


def load_variant_config(config_path: str | os.PathLike, variant: str | None = None):
    """Carrega a configuração de uma variante e confere a compatibilidade com o perfil.

    * ``variant`` omitido: ``config_path`` é carregado como está; se for um arquivo de variante, a
      compatibilidade é conferida (sem variante, devolve o perfil, tratamento principal);
    * ``variant`` informado e ``config_path`` é um perfil: usa ``variant_config_path``;
    * ``variant`` informado e ``config_path`` já é o arquivo dessa variante: aceito; de outra: erro.
    """
    cfg = load_config(config_path)
    if variant is None:
        if cfg.get("variant") is not None:
            check_variant_compatible(cfg)
        return cfg
    if cfg.get("variant") is not None:
        if cfg.variant != variant:
            raise ValueError(f"{config_path} já é o arquivo da variante {cfg.variant!r}, não de {variant!r}")
        check_variant_compatible(cfg)
        return cfg
    path = variant_config_path(config_path, variant)
    variant_cfg = load_config(path)
    if variant_cfg.get("variant") != variant:
        raise ValueError(f"{path}: variant = {variant_cfg.get('variant')!r}, esperado {variant!r}")
    check_variant_compatible(variant_cfg, base_cfg=cfg)
    return variant_cfg
