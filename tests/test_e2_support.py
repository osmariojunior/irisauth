"""Apoio aos testes do MVP e do E2 (não contém testes).

Fornece um extrator de embeddings FABRICADO (sem TensorFlow) e a montagem de um perfil
miniatura com "modelo" e embeddings fabricados, para exercitar o serviço, o CLI e o
experimento sem treinar rede alguma. Nada aqui é resultado experimental.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

#: Porta reservada aos nós iniciados pelos testes do MVP/E2.
PORT = 8546


def chain_skip_reason() -> str | None:
    """Motivo para pular os testes que precisam de um nó local (``None`` se podem rodar)."""
    from irisauth.chain import node as chain_node

    if not chain_node.node_modules_available():
        return "Hardhat não instalado: rode `npm ci` em blockchain/"
    if chain_node.port_in_use(chain_node.DEFAULT_HOST, PORT):
        return f"porta {PORT} ocupada por outro processo"
    return None


class FakeEmbedder:
    """Extrator fabricado: o embedding depende só da identidade (classe) e da captura.

    Aceita como "imagem" uma tupla ``(identidade, captura)`` ou um caminho no layout do
    CASIA (``.../<indivíduo>/<olho>/<arquivo>``). Capturas da mesma identidade ficam
    próximas (cosseno ~0,99 com ``noise=0.12``); identidades diferentes, quase ortogonais.
    """

    height = 8
    width = 8
    pad_value = 255

    def __init__(self, dim: int = 64, noise: float = 0.12, model_sha256: str = "f" * 64) -> None:
        self.embedding_dim = int(dim)
        self.noise = float(noise)
        self.meta = {"model_sha256": model_sha256, "embedding_dim": int(dim)}
        self.calls = 0

    @staticmethod
    def _key(image) -> tuple[str, str]:
        if isinstance(image, tuple):
            return str(image[0]), str(image[1])
        path = Path(image)
        return f"{path.parent.parent.name}/{path.parent.name}", path.stem

    def preprocess(self, image, rgb: bool = False) -> np.ndarray:
        identity, capture = self._key(image)
        raw = hashlib.sha256(identity.encode()).digest() + hashlib.sha256(f"{identity}|{capture}".encode()).digest()
        return np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width).copy()

    def embed_preprocessed(self, images: np.ndarray, batch_size=None, progress=None) -> np.ndarray:
        self.calls += 1
        out = np.empty((images.shape[0], self.embedding_dim), dtype=np.float32)
        for row, image in enumerate(images):
            flat = image.reshape(-1)
            base = np.random.default_rng(flat[:32].astype(np.uint32).tolist()).standard_normal(self.embedding_dim)
            jitter = np.random.default_rng(flat.astype(np.uint32).tolist()).standard_normal(self.embedding_dim)
            vector = base + self.noise * jitter
            out[row] = vector / np.linalg.norm(vector)
        return out

    def embed(self, image) -> np.ndarray:
        return self.embed_preprocessed(self.preprocess(image)[None, ...])[0]


def write_fabricated_profile(base_dir: Path, source_yaml: Path, folds=(0, 1), embedder: FakeEmbedder | None = None,
                             port: int = PORT, e2: dict | None = None) -> Path:
    """Cria um perfil que reusa os dados de ``source_yaml`` com artefatos e resultados próprios.

    Para cada fold grava, em ``<artifacts>/e1/fold<K>`` (``layout.e1_dir``), um ``model.keras`` de
    mentira (bytes quaisquer), o ``model_meta.json`` correspondente, com a impressão digital do
    treino calculada sobre a configuração e a partição atuais (``training_fingerprint_payload``:
    o modelo "confere" com a partição, como um modelo treinado de verdade), e
    ``embeddings_thousand.npz`` calculado com o extrator fabricado. Devolve o caminho do YAML.
    """
    from irisauth.config import load_config
    from irisauth.data import e1_dir, embeddings_path, image_path, layout, load_manifest
    from irisauth.models.train import fingerprint_of, training_fingerprint_payload

    embedder = embedder or FakeEmbedder()
    source = yaml.safe_load(Path(source_yaml).read_text(encoding="utf-8"))
    base_dir = Path(base_dir)
    profile = dict(source)
    profile["_base_"] = str(Path(source_yaml).parent / source["_base_"]) if not Path(source["_base_"]).is_absolute() \
        else source["_base_"]
    profile["paths"] = dict(source["paths"], artifacts=str(base_dir / "artifacts"), results=str(base_dir / "results"))
    profile["protocol"] = dict(source["protocol"], folds=[int(f) for f in folds])
    profile["chain"] = {"rpc_url": f"http://127.0.0.1:{port}", "deployment": str(base_dir / "deployment.json")}
    section = {
        "biohash_bits": 64,
        "n_boot": 40,
        "bits_sweep": [16, 64],
        "node_port": port,
        "protection": {"key_file": str(base_dir / "secrets" / "template_key.bin"), "token_seed": 7},
        "lifecycle": {"n_users": 3, "warmup_users": 1, "seed": 5},
        "throughput": {"n_tx": 8, "repetitions": 1, "workers": 2, "interval": True, "interval_block_time_ms": 200,
                       "operations": ["registerTemplate", "logVerification"]},
    }
    for key, value in (e2 or {}).items():
        section[key] = dict(section[key], **value) if isinstance(value, dict) and isinstance(section.get(key), dict) \
            else value
    profile["e2"] = section
    path = base_dir / "perfil_fabricado.yaml"
    path.write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")

    cfg = load_config(path)
    manifest = load_manifest(cfg, "thousand")
    embeddings = np.stack([embedder.embed(image_path(cfg, rel)) for rel in manifest["rel_path"]])
    for fold in folds:
        model_dir = e1_dir(cfg, fold)
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "model.keras").write_bytes(f"modelo fabricado {layout.rep_tag(fold)}".encode())
        sha = hashlib.sha256((model_dir / "model.keras").read_bytes()).hexdigest()
        payload = training_fingerprint_payload(cfg, fold)
        fingerprint = fingerprint_of(payload)
        (model_dir / "model_meta.json").write_text(json.dumps({
            "fold": fold, "fold_seed": layout.fold_seed(cfg, fold), "synthetic_data": True, "model_sha256": sha,
            "embedding_dim": embedder.embedding_dim,
            "preprocess": {"height": embedder.height, "width": embedder.width, "pad_value": embedder.pad_value},
            "thresholds": {}, "fingerprint": fingerprint, "fingerprint_payload": payload,
        }), encoding="utf-8")
        np.savez_compressed(
            embeddings_path(cfg, fold, "thousand"),
            image_ids=np.asarray(manifest["image_id"].tolist(), dtype=np.str_),
            embeddings=embeddings.astype(np.float32),
            meta=np.asarray(json.dumps({"fold": fold, "model_sha256": sha, "model_fingerprint": fingerprint})),
        )
    return path


def embedder_for(cfg, fold: int, dim: int = 64) -> FakeEmbedder:
    """Extrator fabricado com o hash do "modelo" do fold (como exige o serviço)."""
    from irisauth.data import e1_dir

    meta = json.loads((e1_dir(cfg, fold) / "model_meta.json").read_text(encoding="utf-8"))
    return FakeEmbedder(dim=dim, model_sha256=meta["model_sha256"])
