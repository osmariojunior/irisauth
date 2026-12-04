"""Convenções de nomes, caminhos e formatos de arquivo compartilhadas por todos os módulos.

Tudo aqui deriva da configuração (``cfg.paths``, ``cfg.protocol`` e ``cfg.variant``); nenhum
módulo deve montar caminhos "na mão". Os formatos estão descritos em ``data/README.md``.

A repetição do experimento é o FOLD da validação cruzada por indivíduo (inteiro de 0 a
``n_folds - 1``). Todo nome ou caminho derivado da repetição sai dos ajudantes deste módulo
(``rep_tag``, ``thousand_pairset_name``, ``split_path``, ``e1_dir`` etc.): nenhum outro lugar
escreve ``f"fold{...}"``. A semente dos geradores aleatórios de um fold vem de ``fold_seed``;
o índice do fold nunca é usado como semente.

Artefatos do esquema antigo (repetições por semente: ``thousand_seed<SEED>.json``,
``thousand_<parte>_seed<SEED>.npz``, manifesto sem ``content_sha256``, conjunto de pares sem
``identical_rule``) são RECUSADOS com mensagem clara, nunca usados.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

DATASETS: tuple[str, ...] = ("thousand", "interval", "lamp", "syn")
# ``content_sha256`` (SHA-256 dos bytes do arquivo da imagem) é sempre a ÚLTIMA coluna.
MANIFEST_COLUMNS: list[str] = [
    "image_id", "dataset", "subject_id", "eye", "class_id", "rel_path", "width", "height", "content_sha256",
]
MANIFEST_INT_COLUMNS: tuple[str, ...] = ("width", "height")
MANIFEST_TEXT_COLUMNS: tuple[str, ...] = tuple(c for c in MANIFEST_COLUMNS if c not in MANIFEST_INT_COLUMNS)
PAIRSET_ARRAYS: tuple[str, ...] = (
    "image_ids", "idx_a", "idx_b", "label", "subjects", "subj_a", "subj_b",
)
# Conjuntos de pares entre sensores (todas as imagens do subconjunto).
CROSS_SENSOR_PAIRSETS: dict[str, str] = {"interval_all": "interval", "lamp_all": "lamp"}
# Regra dos pares de arquivos idênticos (gravada nos metadados de todo conjunto de pares).
IDENTICAL_RULE = "exclude_same_content_hash"

# Nomes dos sistemas nos arquivos de escores.
SYSTEM_A_DEFAULT = "cnn"       # tratamento principal (sem variante)
SYSTEM_B = "openiris"          # open-iris; ``openiris_<algo>`` são análises de sensibilidade do sistema B

SPLIT_PARTS: tuple[str, ...] = ("train", "val", "test")
# Esquema (final) do arquivo de partição de um fold.
SPLIT_KEYS: tuple[str, ...] = (
    "dataset", "fold", "n_folds", "partition_seed", "n_val_subjects", "subjects_sha256",
    "train_subjects", "val_subjects", "test_subjects",
)
# Campos que entram em ``split_content_sha256`` (o conteúdo semântico da partição de um fold).
SPLIT_CONTENT_KEYS: tuple[str, ...] = (
    "fold", "n_folds", "partition_seed", "n_val_subjects", "train_subjects", "val_subjects", "test_subjects",
)

_REP_PREFIX = "fold"
_PAIRSET_RE = re.compile(r"^thousand_(test|val)_fold(\d+)$")
_OLD_PAIRSET_RE = re.compile(r"^thousand_(test|val)_seed\d+$")
_OLD_SCHEME_HINT = (
    "esquema antigo (repetições por semente). A repetição agora é o fold: apague esses arquivos e "
    "execute python -m irisauth.data.prepare --config <yaml> --force"
)


# ----------------------------------------------------------------------------
# Identificadores
# ----------------------------------------------------------------------------

def make_class_id(dataset: str, subject_id: str, eye: str) -> str:
    """``<dataset>:<subject_id>:<eye>`` (uma classe biométrica = um olho de um indivíduo)."""
    return f"{dataset}:{subject_id}:{eye}"


def make_image_id(dataset: str, subject_id: str, eye: str, stem: str) -> str:
    """``<dataset>/<subject_id>/<eye>/<nome do arquivo sem extensão>``."""
    return f"{dataset}/{subject_id}/{eye}/{stem}"


# ----------------------------------------------------------------------------
# Repetição (fold), semente do fold e variante
# ----------------------------------------------------------------------------

def _as_fold(fold) -> int:
    """Converte para ``int`` exigindo um inteiro >= 0 (``bool``, ``float`` e texto são recusados)."""
    if isinstance(fold, (bool, np.bool_)) or not isinstance(fold, (int, np.integer)):
        raise ValueError(f"fold inválido: {fold!r} (esperado um inteiro >= 0)")
    if int(fold) < 0:
        raise ValueError(f"fold inválido: {fold!r} (esperado um inteiro >= 0)")
    return int(fold)


def n_folds(cfg) -> int:
    """``cfg.protocol.cv.n_folds``: número de blocos de indivíduos (cada bloco é teste uma vez)."""
    return int(cfg.protocol.cv.n_folds)


def folds(cfg) -> list[int]:
    """``cfg.protocol.folds``: folds a executar (subconjunto de ``range(n_folds)``)."""
    return [check_fold(cfg, f) for f in cfg.protocol.folds]


def check_fold(cfg, fold: int) -> int:
    """Devolve ``fold`` como ``int`` depois de conferir que está em ``range(n_folds)``.

    É a barreira contra o engano de passar a SEMENTE do fold (11, 23, ...) onde se espera o
    índice do fold. Não compara com ``protocol.folds`` (que só diz quais folds executar).
    """
    k, total = _as_fold(fold), n_folds(cfg)
    if k >= total:
        raise ValueError(
            f"fold {k} fora do protocolo: os folds vão de 0 a {total - 1} (protocol.cv.n_folds = {total}). "
            "A repetição é o índice do fold, não a semente do fold."
        )
    return k


def rep_tag(fold: int) -> str:
    """Rótulo da repetição em nomes de arquivos e diretórios: ``fold<K>`` (valida inteiro >= 0)."""
    return f"{_REP_PREFIX}{_as_fold(fold)}"


def fold_seed(cfg, fold: int) -> int:
    """Semente dos geradores aleatórios do fold: ``cfg.protocol.fold_seeds[fold]``.

    Único lugar que traduz fold em semente (inicialização do modelo, embaralhamento, aumento de
    dados, sorteios por repetição do E2/E3). O índice do fold nunca é semente.
    """
    return int(cfg.protocol.fold_seeds[check_fold(cfg, fold)])


def variant(cfg) -> str | None:
    """``cfg.variant`` (nome da variante do sistema A) ou ``None`` no tratamento principal."""
    value = cfg.get("variant") if hasattr(cfg, "get") else getattr(cfg, "variant", None)
    return None if value is None else str(value)


def system_a_name(cfg) -> str:
    """Nome do sistema A nos arquivos de escores: ``cnn`` sem variante; o nome da variante caso contrário."""
    return variant(cfg) or SYSTEM_A_DEFAULT


def thousand_pairset_name(part: str, fold: int) -> str:
    """Nome do conjunto de pares do Thousand: ``thousand_<test|val>_fold<K>``."""
    if part not in {"test", "val"}:
        raise ValueError(f"partição inválida para conjunto de pares: {part!r}")
    return f"thousand_{part}_{rep_tag(fold)}"


def parse_thousand_pairset_name(name: str) -> tuple[str, int] | None:
    """Inverso de ``thousand_pairset_name``: ``(parte, fold)``, ou ``None`` para os conjuntos entre sensores.

    Um nome do esquema antigo (``thousand_<parte>_seed<SEED>``) ou desconhecido gera ``ValueError``.
    """
    if name in CROSS_SENSOR_PAIRSETS:
        return None
    match = _PAIRSET_RE.match(str(name))
    if match is not None:
        return match.group(1), int(match.group(2))
    if _OLD_PAIRSET_RE.match(str(name)):
        raise ValueError(f"conjunto de pares {name!r} tem nome do {_OLD_SCHEME_HINT}")
    raise ValueError(f"conjunto de pares desconhecido: {name!r}")


def pairset_names(cfg, fold: int | None = None) -> list[str]:
    """Lista os conjuntos de pares do protocolo.

    Com ``fold`` informado, devolve os quatro conjuntos avaliados naquela repetição (teste e
    validação do Thousand + Interval + Lamp); sem ``fold``, os de todos os folds a executar
    (``protocol.folds``).
    """
    chosen = [check_fold(cfg, fold)] if fold is not None else folds(cfg)
    names: list[str] = []
    for k in chosen:
        names.append(thousand_pairset_name("test", k))
        names.append(thousand_pairset_name("val", k))
    names.extend(CROSS_SENSOR_PAIRSETS)
    return names


def pairset_dataset(name: str) -> str:
    """Subconjunto (dataset) ao qual um conjunto de pares pertence."""
    if name in CROSS_SENSOR_PAIRSETS:
        return CROSS_SENSOR_PAIRSETS[name]
    parse_thousand_pairset_name(name)  # ValueError para nome desconhecido ou do esquema antigo
    return "thousand"


# ----------------------------------------------------------------------------
# Caminhos
# ----------------------------------------------------------------------------

def manifest_path(cfg, dataset: str) -> Path:
    return Path(cfg.paths.manifests) / f"{dataset}.csv"


def summary_path(cfg, dataset: str) -> Path:
    return Path(cfg.paths.manifests) / f"{dataset}_summary.json"


def split_path(cfg, fold: int) -> Path:
    """``<splits>/thousand_fold<K>.json`` (partição por indivíduo do fold)."""
    return Path(cfg.paths.splits) / f"thousand_{rep_tag(check_fold(cfg, fold))}.json"


def folds_map_path(cfg) -> Path:
    """``<splits>/thousand_folds.json``: mapa ``indivíduo -> fold de teste``.

    Arquivo DERIVADO e não autoritativo: a fonte de verdade são os arquivos por fold.
    """
    return Path(cfg.paths.splits) / "thousand_folds.json"


def pairs_path(cfg, name: str) -> Path:
    return Path(cfg.paths.pairs) / f"{name}.npz"


def image_path(cfg, rel_path: str) -> Path:
    """Caminho absoluto de uma imagem a partir do ``rel_path`` do manifesto."""
    return Path(cfg.paths.raw) / rel_path


def cache_dir(cfg) -> Path:
    return Path(cfg.paths.artifacts) / "cache"


def e1_primary_dir(cfg, fold: int) -> Path:
    """``<artifacts>/e1/fold<K>``: saídas do tratamento principal (nunca depende de variante)."""
    return Path(cfg.paths.artifacts) / "e1" / rep_tag(check_fold(cfg, fold))


def e1_dir(cfg, fold: int) -> Path:
    """Diretório do sistema A no fold (modelo, embeddings e escores).

    Sem variante é ``e1_primary_dir``; com variante,
    ``<artifacts>/e1_variantes/<variante>/fold<K>``.
    """
    name = variant(cfg)
    if name is None:
        return e1_primary_dir(cfg, fold)
    return Path(cfg.paths.artifacts) / "e1_variantes" / name / rep_tag(check_fold(cfg, fold))


def e1_results_dir(cfg) -> Path:
    """``<results>/e1`` ou, com variante, ``<results>/e1_variantes/<variante>``."""
    name = variant(cfg)
    if name is None:
        return Path(cfg.paths.results) / "e1"
    return Path(cfg.paths.results) / "e1_variantes" / name


def embeddings_path(cfg, fold: int, dataset: str) -> Path:
    """``<e1_dir>/embeddings_<dataset>.npz``."""
    return e1_dir(cfg, fold) / f"embeddings_{dataset}.npz"


def is_baseline_system(system: str) -> bool:
    """True para os sistemas do open-iris (``openiris`` e as sensibilidades ``openiris_<algo>``)."""
    return system == SYSTEM_B or str(system).startswith(SYSTEM_B + "_")


def scores_path(cfg, fold: int, system: str, pairset: str) -> Path:
    """``scores_<system>_<pairset>.npz`` do fold.

    Sistemas do open-iris (``openiris`` e ``openiris_<algo>``): sempre em ``e1_primary_dir``, porque
    os escores do baseline não se duplicam por variante. Demais sistemas: em ``e1_dir``.
    """
    base = e1_primary_dir(cfg, fold) if is_baseline_system(system) else e1_dir(cfg, fold)
    return base / f"scores_{system}_{pairset}.npz"


def codes_path(cfg, dataset: str) -> Path:
    """``<artifacts>/openiris/<dataset>/codes.npz`` (iris codes do sistema B)."""
    return Path(cfg.paths.artifacts) / "openiris" / dataset / "codes.npz"


def old_scheme_files(directory: Path) -> list[Path]:
    """Arquivos de partição ou de pares com nome do esquema antigo (``*_seed<SEED>.*``) em um diretório."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    pattern = re.compile(r"^thousand_(?:(?:test|val)_)?seed\d+\.(?:json|npz)$")
    return sorted(p for p in directory.iterdir() if p.is_file() and pattern.match(p.name))


def refuse_old_scheme(directory: Path) -> None:
    """Falha (``RuntimeError``) se o diretório ainda tem partições ou pares do esquema antigo."""
    stale = old_scheme_files(directory)
    if stale:
        names = ", ".join(p.name for p in stale[:6]) + (" ..." if len(stale) > 6 else "")
        raise RuntimeError(f"{directory} contém {len(stale)} arquivo(s) do {_OLD_SCHEME_HINT}: {names}")


# ----------------------------------------------------------------------------
# Hashes
# ----------------------------------------------------------------------------

def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    """SHA-256 dos BYTES de um arquivo (proveniência: qual arquivo foi usado).

    Não use em impressões digitais que decidem reaproveitamento: um arquivo regravado com o mesmo
    conteúdo (outra indentação, uma coluna a mais) muda este hash. Para isso existem
    ``split_content_sha256``, ``rows_content_sha256`` e ``pairset_content_sha256``.
    """
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def ids_sha256(ids: Iterable[str]) -> str:
    """SHA-256 de uma lista ordenada de identificadores (uma linha ``<id>\\n`` por item, UTF-8)."""
    h = hashlib.sha256()
    for item in ids:
        h.update(str(item).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def subjects_sha256(manifest: pd.DataFrame) -> str:
    """SHA-256 da lista ORDENADA de indivíduos de um manifesto (estável se o manifesto ganhar colunas)."""
    return ids_sha256(sorted({str(s) for s in manifest["subject_id"]}))


def split_content_sha256(split: Mapping) -> str:
    """SHA-256 do conteúdo semântico da partição de um fold.

    JSON canônico (``sort_keys=True``, separadores compactos) de exatamente ``{fold, n_folds,
    partition_seed, n_val_subjects, train_subjects, val_subjects, test_subjects}``. Não muda com
    a indentação do arquivo nem com chaves extras; muda se qualquer indivíduo trocar de lista.
    É este hash (e não o dos bytes do arquivo) que entra na impressão digital do treino.
    """
    missing = [k for k in SPLIT_CONTENT_KEYS if k not in split]
    if missing:
        raise ValueError(f"partição sem as chaves {missing}: não é possível calcular split_content_sha256")
    payload = {
        "fold": int(split["fold"]),
        "n_folds": int(split["n_folds"]),
        "partition_seed": int(split["partition_seed"]),
        "n_val_subjects": int(split["n_val_subjects"]),
        "train_subjects": [str(s) for s in split["train_subjects"]],
        "val_subjects": [str(s) for s in split["val_subjects"]],
        "test_subjects": [str(s) for s in split["test_subjects"]],
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_ROWS_COLUMNS: tuple[str, ...] = ("image_id", "class_id", "subject_id", "content_sha256")


def rows_content_sha256(df: pd.DataFrame, *more: pd.DataFrame) -> str:
    """SHA-256 do conteúdo de linhas do manifesto: quais imagens, de que classe, de que indivíduo, com que bytes.

    Para cada tabela, uma linha ``image_id,class_id,subject_id,content_sha256\\n`` (UTF-8) por
    imagem, em ordem crescente de ``image_id`` (a ordem das linhas de entrada é irrelevante).
    Com mais de uma tabela (``rows_content_sha256(treino, validação)``), os blocos são encadeados
    na ordem dada, separados por uma linha ``--\\n``: assim o hash também amarra qual imagem está
    em qual bloco. Com uma tabela só, o resultado é o hash simples das linhas.
    """
    h = hashlib.sha256()
    for position, table in enumerate((df, *more)):
        missing = [c for c in _ROWS_COLUMNS if c not in table.columns]
        if missing:
            raise ValueError(f"rows_content_sha256: colunas ausentes: {missing}")
        if position:
            h.update(b"--\n")
        ordered = table.sort_values("image_id", kind="stable")
        if ordered["image_id"].duplicated().any():
            raise ValueError("rows_content_sha256: image_id repetido")
        for row in zip(*(ordered[c].tolist() for c in _ROWS_COLUMNS)):
            h.update(",".join(str(v) for v in row).encode("utf-8"))
            h.update(b"\n")
    return h.hexdigest()


def pairset_content_sha256(pairset) -> str:
    """SHA-256 do conteúdo de um conjunto de pares: ``image_ids``, ``idx_a``, ``idx_b`` e ``label``.

    Aceita um :class:`PairSet` ou um dicionário com esses arrays. Serialização: para cada campo, na
    ordem acima, uma linha ``<campo>:<n>\\n`` seguida do conteúdo (``image_ids``: uma linha UTF-8
    por id; ``idx_a``/``idx_b``: int32 little-endian; ``label``: int8). Não depende da compressão
    do NPZ nem dos metadados.
    """
    def field(key: str):
        return pairset[key] if isinstance(pairset, Mapping) else getattr(pairset, key)

    h = hashlib.sha256()
    ids = [str(i) for i in np.asarray(field("image_ids")).tolist()]
    h.update(f"image_ids:{len(ids)}\n".encode("utf-8"))
    for image_id in ids:
        h.update(image_id.encode("utf-8"))
        h.update(b"\n")
    for key, dtype in (("idx_a", "<i4"), ("idx_b", "<i4"), ("label", "i1")):
        values = np.ascontiguousarray(np.asarray(field(key)), dtype=dtype)
        h.update(f"{key}:{values.size}\n".encode("utf-8"))
        h.update(values.tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------
# Manifesto
# ----------------------------------------------------------------------------

def load_manifest(cfg, dataset: str) -> pd.DataFrame:
    """Lê o manifesto de um subconjunto (ids como texto, preservando zeros à esquerda)."""
    path = manifest_path(cfg, dataset)
    if not path.is_file():
        raise FileNotFoundError(
            f"manifesto não encontrado: {path}. Execute: python -m irisauth.data.prepare --config <yaml>"
        )
    df = pd.read_csv(path, dtype={c: str for c in MANIFEST_TEXT_COLUMNS}, keep_default_na=False)
    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        hint = (
            " (manifesto do esquema antigo, sem o hash do conteúdo das imagens: refaça com "
            "python -m irisauth.data.prepare --config <yaml> --force)"
            if "content_sha256" in missing else ""
        )
        raise ValueError(f"{path}: colunas ausentes no manifesto: {missing}{hint}")
    for col in MANIFEST_INT_COLUMNS:
        df[col] = df[col].astype("int32")
    # dtype object (str do Python) para que comparações e ordenações sejam estáveis. A conversão é
    # feita por NOME de coluna, para não depender da posição das colunas no arquivo.
    for col in MANIFEST_TEXT_COLUMNS:
        df[col] = df[col].astype(object)
    return df[MANIFEST_COLUMNS]


def save_manifest(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    df[MANIFEST_COLUMNS].to_csv(tmp, index=False)
    tmp.replace(path)


# ----------------------------------------------------------------------------
# Partição (fold)
# ----------------------------------------------------------------------------

def read_split_file(path: Path) -> dict:
    """Lê o JSON de uma partição sem conferir nada além de ser um objeto (uso interno e de testes)."""
    with Path(path).open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: a partição deve ser um objeto JSON")
    return data


def check_split(split: Mapping, source: str = "partição") -> None:
    """Conferências baratas de uma partição: chaves do esquema, listas sem repetição e disjuntas.

    Falha com ``ValueError``. Não consulta o manifesto (ver ``validate_split``).
    """
    if "fold" not in split and "seed" in split:
        raise ValueError(f"{source}: arquivo do {_OLD_SCHEME_HINT}")
    missing = [k for k in SPLIT_KEYS if k not in split]
    if missing:
        raise ValueError(f"{source}: chaves ausentes na partição: {missing}")
    sets: dict[str, set] = {}
    for part in SPLIT_PARTS:
        values = split[f"{part}_subjects"]
        if not isinstance(values, list) or not all(isinstance(s, str) for s in values):
            raise ValueError(f"{source}: {part}_subjects deve ser uma lista de ids em texto")
        sets[part] = set(values)
        if len(sets[part]) != len(values):
            raise ValueError(f"{source}: indivíduos repetidos em {part}_subjects")
    for a, b, label in (("train", "val", "treino e validação"), ("train", "test", "treino e teste"),
                        ("val", "test", "validação e teste")):
        shared = sets[a] & sets[b]
        if shared:
            raise ValueError(
                f"{source}: {label} compartilham {len(shared)} indivíduo(s) (ex.: {sorted(shared)[0]})"
            )
    if len(split["val_subjects"]) != int(split["n_val_subjects"]):
        raise ValueError(
            f"{source}: val_subjects tem {len(split['val_subjects'])} indivíduos, mas n_val_subjects = "
            f"{split['n_val_subjects']}"
        )


def load_split(cfg, fold: int) -> dict:
    """Lê ``splits/thousand_fold<K>.json`` e confere o que é barato conferir.

    Esquema: ``{dataset, fold, n_folds, partition_seed, n_val_subjects, subjects_sha256,
    train_subjects, val_subjects, test_subjects}``.

    Conferências (``ValueError`` se falharem): chaves do esquema, índice do fold, listas disjuntas
    duas a duas e ``n_folds``/``partition_seed``/``n_val_subjects`` iguais aos de
    ``cfg.protocol.cv``. Nunca compara com ``protocol.folds`` e NÃO consulta o manifesto: quem tem
    o manifesto em mãos (treino, construtor de pares) chama também ``validate_split``.
    """
    k = check_fold(cfg, fold)
    path = split_path(cfg, k)
    if not path.is_file():
        refuse_old_scheme(path.parent)
        raise FileNotFoundError(
            f"partição não encontrada: {path}. Execute: python -m irisauth.data.prepare --config <yaml>"
        )
    split = read_split_file(path)
    check_split(split, source=str(path))
    if int(split["fold"]) != k:
        raise ValueError(f"{path}: o arquivo é do fold {split['fold']}, mas foi pedido o fold {k}")
    cv = cfg.protocol.cv
    expected = {
        "dataset": str(cv.dataset),
        "n_folds": int(cv.n_folds),
        "partition_seed": int(cv.partition_seed),
        "n_val_subjects": int(cv.val_subjects),
    }
    for key, value in expected.items():
        if split[key] != value:
            raise ValueError(
                f"{path}: {key} = {split[key]!r}, mas a configuração (protocol.cv) pede {value!r}. "
                "A partição gravada é de outro protocolo: restaure a configuração com que ela foi gerada "
                "ou refaça com python -m irisauth.data.prepare --config <yaml> --force "
                "(isso muda os dados de todos os folds)."
            )
    return split


def validate_split(split: Mapping, manifest: pd.DataFrame) -> None:
    """Confere a partição contra o manifesto (``ValueError`` se divergirem).

    Todo indivíduo da partição existe no manifesto, a união treino + validação + teste é exatamente
    o conjunto de indivíduos do manifesto e ``subjects_sha256`` confere com a lista ordenada de
    indivíduos do manifesto. Chamada por quem já tem o manifesto carregado (``load_training_data``
    e o construtor de pares); fica fora de ``load_split`` para não obrigar a aplicação, o MVP, o E2
    e o E3 a lerem o manifesto.
    """
    source = f"partição do fold {split.get('fold')}"
    check_split(split, source=source)
    known = {str(s) for s in manifest["subject_id"]}
    members: set[str] = set()
    for part in SPLIT_PARTS:
        members |= set(split[f"{part}_subjects"])
    unknown = sorted(members - known)
    if unknown:
        raise ValueError(
            f"{source}: {len(unknown)} indivíduo(s) não existem no manifesto (ex.: {unknown[0]}); "
            "o manifesto mudou depois de a partição ser gerada"
        )
    absent = sorted(known - members)
    if absent:
        raise ValueError(
            f"{source}: {len(absent)} indivíduo(s) do manifesto não estão em nenhuma lista (ex.: {absent[0]}); "
            "o manifesto mudou depois de a partição ser gerada"
        )
    if split["subjects_sha256"] != ids_sha256(sorted(known)):
        raise ValueError(f"{source}: subjects_sha256 não confere com os indivíduos do manifesto")


def split_images(cfg, fold: int, part: str, manifest: pd.DataFrame | None = None) -> pd.DataFrame:
    """Linhas do manifesto do Thousand pertencentes a uma partição (train, val ou test) do fold."""
    if part not in SPLIT_PARTS:
        raise ValueError(f"partição inválida: {part!r}")
    split = load_split(cfg, fold)
    df = manifest if manifest is not None else load_manifest(cfg, "thousand")
    wanted = set(split[f"{part}_subjects"])
    return df[df["subject_id"].isin(wanted)].sort_values("image_id").reset_index(drop=True)


# ----------------------------------------------------------------------------
# Conjuntos de pares
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class PairSet:
    """Conjunto de pares de comparação (mesmo conjunto para os sistemas A e B).

    Atributos:
        name:      nome do conjunto (ex.: ``thousand_test_fold0``).
        image_ids: imagens envolvidas, em ordem (array de str).
        idx_a, idx_b: índices int32 em ``image_ids`` (sempre ``idx_a < idx_b``).
        label:     int8, 1 = genuíno (mesma classe), 0 = impostor (indivíduos diferentes).
        subjects:  ids únicos dos indivíduos (array de str, ordenado).
        subj_a, subj_b: índices int32 em ``subjects`` de cada lado do par.
        meta:      dicionário com a proveniência (contagens, semente, regras etc.).
    """

    name: str
    image_ids: np.ndarray
    idx_a: np.ndarray
    idx_b: np.ndarray
    label: np.ndarray
    subjects: np.ndarray
    subj_a: np.ndarray
    subj_b: np.ndarray
    meta: dict

    @property
    def n_pairs(self) -> int:
        return int(self.label.shape[0])

    @property
    def n_genuine(self) -> int:
        return int(np.count_nonzero(self.label == 1))

    @property
    def n_impostor(self) -> int:
        return int(np.count_nonzero(self.label == 0))

    def __len__(self) -> int:
        return self.n_pairs

    def align(self, available_ids: Sequence[str]) -> np.ndarray:
        """Posição de cada ``image_ids`` em ``available_ids`` (-1 se ausente).

        Uso típico: ``rows = ps.align(emb_ids); a = emb[rows[ps.idx_a]]``.
        """
        position = {str(image_id): i for i, image_id in enumerate(available_ids)}
        return np.fromiter(
            (position.get(str(image_id), -1) for image_id in self.image_ids),
            dtype=np.int64,
            count=len(self.image_ids),
        )


def save_pairset(path: Path, arrays: dict, meta: dict) -> None:
    """Grava um conjunto de pares em NPZ compactado (sem pickle)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "image_ids": np.asarray(arrays["image_ids"], dtype=np.str_),
        "idx_a": np.asarray(arrays["idx_a"], dtype=np.int32),
        "idx_b": np.asarray(arrays["idx_b"], dtype=np.int32),
        "label": np.asarray(arrays["label"], dtype=np.int8),
        "subjects": np.asarray(arrays["subjects"], dtype=np.str_),
        "subj_a": np.asarray(arrays["subj_a"], dtype=np.int32),
        "subj_b": np.asarray(arrays["subj_b"], dtype=np.int32),
        "meta": np.asarray(json.dumps(meta, ensure_ascii=False, sort_keys=True)),
    }
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)


def read_pairset_meta(path: Path) -> dict:
    """Lê apenas os metadados de um conjunto de pares já gravado."""
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data["meta"])) if "meta" in data.files else {}


def check_pairset_meta(meta: Mapping, source: str) -> None:
    """Recusa (``RuntimeError``) um conjunto de pares que não foi gerado com a regra dos idênticos."""
    if meta.get("identical_rule") != IDENTICAL_RULE:
        raise RuntimeError(
            f"{source}: conjunto de pares sem identical_rule = {IDENTICAL_RULE!r} (gerado pelo construtor "
            "antigo ou sem os hashes de conteúdo): os pares de arquivos idênticos não foram excluídos. "
            "Refaça com python -m irisauth.data.prepare --config <yaml> --force"
        )


def load_pairs(cfg, name: str) -> PairSet:
    """Lê ``pairs/<name>.npz`` como :class:`PairSet`.

    Recusa nomes do esquema antigo (``thousand_<parte>_seed<SEED>``) e arquivos cujos metadados não
    trazem ``identical_rule`` (gerados antes da exclusão dos pares de arquivos idênticos).
    """
    if _OLD_PAIRSET_RE.match(str(name)):
        raise ValueError(f"conjunto de pares {name!r} tem nome do {_OLD_SCHEME_HINT}")
    path = pairs_path(cfg, name)
    if not path.is_file():
        refuse_old_scheme(path.parent)
        raise FileNotFoundError(
            f"conjunto de pares não encontrado: {path}. Execute: python -m irisauth.data.prepare --config <yaml>"
        )
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"])) if "meta" in data.files else {}
        check_pairset_meta(meta, str(path))
        return PairSet(
            name=name,
            image_ids=data["image_ids"],
            idx_a=data["idx_a"],
            idx_b=data["idx_b"],
            label=data["label"],
            subjects=data["subjects"],
            subj_a=data["subj_a"],
            subj_b=data["subj_b"],
            meta=meta,
        )
