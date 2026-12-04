"""Proteção de template do experimento E2.

Módulos:
    biohash     BioHashing (template cancelável) com projeção determinística.
    scenarios   Escores protegidos nos cenários de token secreto, token
                comprometido e desvinculação (função e CLI).
    commitment  Compromisso keccak256 do template e hash do identificador do usuário.
    crypto      AES-256-GCM do template em repouso e gestão da chave.
    store       Repositório de templates fora da cadeia (SQLite).
    settings    Leitura de ``cfg.e2.protection`` e caminhos derivados.

Fluxo de cadastro (resumo)::

    token = generate_token()                                 # fica com o usuário
    template = biohash_bytes(embedding, token, n_bits)       # irisauth.protection.biohash
    salt = generate_salt()
    commitment = template_commitment(template, salt)         # vai para o contrato
    uid = user_id_hash(generate_user_id())                   # vai para o contrato
    store.put(uid, version, template, salt=salt, n_bits=n_bits, model_id=model_id)

Na verificação: ``template, record = store.load_template(uid)``, conferir
``verify_commitment(template, record.salt, <hash da cadeia>)``, gerar o BioHash
da amostra com o token apresentado e comparar com ``template_similarity``.
"""
# ATENÇÃO: a função ``biohash`` NÃO é reexportada aqui, para que
# ``irisauth.protection.biohash`` continue sendo o módulo. Use
# ``from irisauth.protection.biohash import biohash``.
from .biohash import (
    ALGORITHM_ID,
    TOKEN_BYTES,
    biohash_batch,
    biohash_by_class,
    biohash_bytes,
    bits_to_bytes,
    bytes_to_bits,
    derive_token,
    gaussian_matrix,
    generate_token,
    hamming_distance,
    hamming_similarity,
    pack_bits,
    projection_matrices,
    projection_matrix,
    template_nbytes,
    template_similarity,
    unpack_bits,
)
from .commitment import (
    from_hex,
    generate_salt,
    generate_user_id,
    keccak256,
    template_commitment,
    to_hex,
    user_id_hash,
    verify_commitment,
)
from .crypto import (
    TemplateCipher,
    TemplateDecryptionError,
    build_aad,
    cipher_from_config,
    generate_key,
    key_id,
    load_key,
)
from .settings import protected_scores_path, protection_settings, store_path
from .store import TemplateExistsError, TemplateNotFoundError, TemplateRecord, TemplateStore

__all__ = [
    "ALGORITHM_ID", "TOKEN_BYTES", "biohash_batch", "biohash_by_class", "biohash_bytes",
    "bits_to_bytes", "bytes_to_bits", "derive_token", "gaussian_matrix", "generate_token",
    "hamming_distance", "hamming_similarity", "pack_bits", "projection_matrices", "projection_matrix",
    "template_nbytes", "template_similarity", "unpack_bits",
    "from_hex", "generate_salt", "generate_user_id", "keccak256", "template_commitment", "to_hex",
    "user_id_hash", "verify_commitment",
    "TemplateCipher", "TemplateDecryptionError", "build_aad", "cipher_from_config", "generate_key",
    "key_id", "load_key",
    "SCENARIOS", "class_ids_from_image_ids", "experiment_tokens", "protected_scores", "score_pairs",
    "score_pairs_reference",
    "protected_scores_path", "protection_settings", "store_path",
    "TemplateExistsError", "TemplateNotFoundError", "TemplateRecord", "TemplateStore",
]

# Os nomes de ``scenarios`` são reexportados sob demanda para que
# ``python -m irisauth.protection.scenarios`` não importe o módulo duas vezes.
_SCENARIO_NAMES = {
    "SCENARIOS", "class_ids_from_image_ids", "experiment_tokens", "protected_scores", "score_pairs",
    "score_pairs_reference",
}


def __getattr__(name: str):
    if name in _SCENARIO_NAMES:
        from . import scenarios

        return getattr(scenarios, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
