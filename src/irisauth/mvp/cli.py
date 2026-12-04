"""Linha de comando do MVP: cadastro, verificação, revogação, reemissão e auditoria.

Uso (todas as opções globais vêm ANTES do subcomando):

    python -m irisauth.mvp.cli --config configs/smoke.yaml up            # nó local + contrato (2º plano)
    python -m irisauth.mvp.cli --config configs/smoke.yaml calibrate     # limiar protegido (validação, fold 0)
    python -m irisauth.mvp.cli --config configs/smoke.yaml calibrate --all-folds   # todos de protocol.folds
    python -m irisauth.mvp.cli --config configs/smoke.yaml enroll  --image olho.jpg --token-file t.token
    python -m irisauth.mvp.cli --config configs/smoke.yaml verify  --user <id> --image outra.jpg --token-file t.token
    python -m irisauth.mvp.cli --config configs/smoke.yaml revoke  --user <id>
    python -m irisauth.mvp.cli --config configs/smoke.yaml reissue --user <id> --image olho.jpg --token-file t2.token
    python -m irisauth.mvp.cli --config configs/smoke.yaml audit   --user <id>
    python -m irisauth.mvp.cli --config configs/smoke.yaml status  [--user <id>]
    python -m irisauth.mvp.cli --config configs/smoke.yaml down          # encerra o nó
    python -m irisauth.mvp.cli --config configs/smoke.yaml demo          # ciclo completo em um nó efêmero

Nó local: ``up`` sobe um nó Hardhat em segundo plano e implanta o contrato; ``node`` faz
o mesmo em primeiro plano (Ctrl+C encerra); ``down`` encerra o nó de ``up``. Os comandos
de operação aceitam ``--start-node`` para subir o nó automaticamente quando nenhum está
no ar. O estado da cadeia existe apenas enquanto o nó estiver no ar.

Modelo: o do fold ``e2.mvp.fold`` (fold 0 por padrão; ``--fold K`` escolhe outro, ``K`` de 0
a ``n_folds - 1``, que NÃO é a semente do fold). A ``demo`` usa imagens de indivíduos do bloco
de TESTE desse fold, que o modelo nunca viu. Um modelo que não confere com a configuração e a
partição atuais gera um aviso (a calibração, por sua vez, o recusa).

Identificador do usuário: use um PSEUDÔNIMO (o ``enroll`` sorteia um se ``--user`` não
for dado). Nunca informe nome, CPF ou e-mail. Titular: ``enroll --holder <conta>`` grava a
conta do titular, que também pode revogar o registro; sem a opção, o registro fica sem
titular (endereço zero).

Token: o ``enroll``/``reissue`` devolve o token do usuário UMA única vez. Com
``--token-file`` ele é gravado em um arquivo com permissão 0600; sem isso, é impresso em
hexadecimal. O serviço não guarda o token.

Código de saída: 0 em caso de sucesso (no ``verify``, verificação ACEITA); 2 quando a
verificação é rejeitada; 1 em caso de erro.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from irisauth.config import add_config_argument, cli_errors, load_config, setup_logging
from irisauth.mvp import runtime
from irisauth.mvp.settings import SMOKE_NOTICE, e2_settings, is_smoke

__all__ = ["main", "build_parser"]


# ---------------------------------------------------------------------------- utilidades
def _write_token(path: Path, token: bytes) -> None:
    """Grava o token em hexadecimal com permissão 0600 (recusa sobrescrever)."""
    path = Path(path).expanduser()
    if path.exists():
        raise RuntimeError(f"{path} já existe; escolha outro arquivo para o token (ele não é sobrescrito)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as handle:
        handle.write(token.hex() + "\n")


def _read_token(args) -> bytes:
    if getattr(args, "token", None):
        text = args.token
    elif getattr(args, "token_file", None):
        path = Path(args.token_file).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"arquivo de token não encontrado: {path}")
        text = path.read_text(encoding="ascii")
    else:
        raise ValueError("informe o token do usuário com --token <hex> ou --token-file <arquivo>")
    text = text.strip()
    text = text[2:] if text.startswith(("0x", "0X")) else text
    try:
        token = bytes.fromhex(text)
    except ValueError as exc:
        raise ValueError("token inválido: esperado hexadecimal") from exc
    if len(token) != 32:
        raise ValueError(f"token inválido: esperado 32 bytes (64 dígitos hexadecimais), lidos {len(token)}")
    return token


def _image(args) -> Path:
    path = Path(args.image).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"imagem não encontrada: {path}")
    return path


def _emit(args, payload: dict, lines: list[str]) -> None:
    """Imprime o resultado em JSON (``--json``) ou em texto."""
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    else:
        for line in lines:
            print(line)


def _fmt_ms(value: Any) -> str:
    return "n/d" if value is None else f"{float(value):.1f} ms".replace(".", ",")


def _timing_lines(timings: dict, chain: dict | None) -> list[str]:
    lines = [
        "Tempos: "
        + ", ".join(
            f"{label} {_fmt_ms(timings.get(key))}"
            for label, key in (
                ("pré-processamento", "preprocess_ms"),
                ("embedding", "embedding_ms"),
                ("BioHash", "biohash_ms"),
                ("cifragem/repositório", "store_ms"),
                ("cadeia", "chain_ms"),
                ("total", "total_ms"),
            )
        )
    ]
    if chain:
        lines.append(
            f"Cadeia: transação {chain['tx_hash']} | bloco {chain['block_number']} | gás {chain['gas_used']}"
        )
    return lines


def _ensure_node(cfg, args) -> None:
    """Sobe o nó em segundo plano se ``--start-node`` foi pedido e nenhum responde."""
    from irisauth.chain.node import rpc_alive

    if rpc_alive(runtime.rpc_url_for(cfg, args.port)):
        return
    if not getattr(args, "start_node", False):
        return  # connect() explica como subir o nó
    state = runtime.start_background_node(cfg, args.port)
    print(
        f"[nó local iniciado em {state['rpc_url']} (pid {state['pid']}); contrato em {state['contract']}. "
        "Ele continua no ar: encerre com o subcomando `down`.]",
        file=sys.stderr,
    )


def _service(cfg, args, store=None, client=None, load_model: bool = True):
    from irisauth.mvp.service import IrisAuthService

    if client is None:
        _ensure_node(cfg, args)
        client = runtime.connect(cfg, args.port)
    service = IrisAuthService.from_config(
        cfg,
        fold=args.fold,
        model_dir=args.model_dir,
        client=client,
        store=store,
        operating_point=args.operating_point,
        threshold=args.threshold,
        device=args.device,
        load_model=load_model,
    )
    if service.partition_warning:
        print(f"[AVISO: {service.partition_warning}]", file=sys.stderr)
    return service


# ---------------------------------------------------------------------------- subcomandos
def _cmd_calibrate(cfg, args) -> int:
    from irisauth.data import e1_dir, folds
    from irisauth.mvp.settings import mvp_fold
    from irisauth.mvp.thresholds import calibrate, thresholds_path

    settings = e2_settings(cfg)
    if args.all_folds:
        if args.fold is not None:
            raise ValueError("use --fold OU --all-folds, não os dois")
        chosen = folds(cfg)
    else:
        chosen = [args.fold if args.fold is not None else mvp_fold(cfg)]
    for fold in chosen:
        document = calibrate(cfg, fold, force=args.force)
        entry = document["by_bits"][str(int(settings["biohash_bits"]))]["scenarios"]
        print(f"Fold {fold}: limiares protegidos em {thresholds_path(e1_dir(cfg, fold))}")
        for scenario, block in entry.items():
            shown = ", ".join(f"{name} = " + f"{value:.4f}".replace(".", ",")
                              for name, value in block["thresholds"].items())
            eer_text = f"{block['val_eer'] * 100:.2f}".replace(".", ",")
            print(f"  cenário {scenario}: {shown} (EER de validação {eer_text}%)")
    return 0


def _cmd_node(cfg, args) -> int:
    return runtime.run_node_foreground(cfg, args.port, mining=args.mining, block_time_ms=args.block_time_ms)


def _cmd_up(cfg, args) -> int:
    state = runtime.start_background_node(cfg, args.port, mining=args.mining, block_time_ms=args.block_time_ms)
    _emit(args, state, [
        f"Nó local no ar em {state['rpc_url']} (pid {state['pid']}, mineração {state['mining']}).",
        f"Contrato IrisRegistry: {state['contract']}",
        f"Implantação: {state['deployment']}",
        "Encerre com o subcomando `down`.",
    ])
    return 0


def _cmd_down(cfg, args) -> int:
    stopped = runtime.stop_background_node(cfg, args.port)
    print("Nó local encerrado." if stopped else "Não havia nó deste MVP em execução nessa porta.")
    return 0


def _cmd_status(cfg, args) -> int:
    from irisauth.chain.node import rpc_alive
    from irisauth.protection.commitment import to_hex, user_id_hash
    from irisauth.protection.settings import store_path

    url = runtime.rpc_url_for(cfg, args.port)
    payload: dict[str, Any] = {"rpc_url": url, "node_alive": rpc_alive(url), "store": str(store_path(cfg))}
    lines = [f"Nó em {url}: {'no ar' if payload['node_alive'] else 'fora do ar'}"]
    if payload["node_alive"]:
        client = runtime.connect(cfg, args.port)
        payload["contract"] = client.address
        payload["operators"] = list(client.operators)
        lines.append(f"Contrato: {client.address} ({len(client.operators)} operadora(s))")
        if args.user:
            uid = user_id_hash(args.user)
            record = client.get_record(uid)
            payload["user_id_hash"] = to_hex(uid)
            payload["record"] = record.to_dict()
            lines.append(f"Usuário {to_hex(uid)}: estado {record.status}, versão {record.version}, "
                         f"titular {_holder_text(getattr(record, 'holder', None))}")
    lines.append(f"Repositório de templates: {payload['store']}")
    _emit(args, payload, lines)
    return 0


def _cmd_enroll(cfg, args) -> int:
    from irisauth.protection.commitment import generate_user_id

    image = _image(args)
    user = args.user or generate_user_id()
    service = _service(cfg, args)
    result = service.enroll(user, image, holder=args.holder)
    payload = result.to_dict(include_token=not args.token_file)
    payload["pseudonymous_id"] = user
    lines = [
        f"Usuário cadastrado. Identificador pseudônimo: {user}",
        f"Versão do template: {result.version} ({result.n_bits} bits, {result.template_bytes} bytes)",
        f"Compromisso na cadeia: {result.template_hash}",
        f"Titular do registro: {_holder_text(result.holder)}",
    ]
    if args.token_file:
        _write_token(Path(args.token_file), result.token)
        payload["token_file"] = str(Path(args.token_file).expanduser())
        lines.append(f"Token do usuário gravado em {payload['token_file']} (não é guardado pelo serviço).")
    else:
        lines.append(f"Token do usuário (guarde-o; não é guardado pelo serviço): {result.token.hex()}")
    _emit(args, payload, lines + _timing_lines(result.timings, result.chain))
    return 0


def _cmd_verify(cfg, args) -> int:
    image = _image(args)
    token = _read_token(args)
    service = _service(cfg, args)
    result = service.verify(args.user, image, token)
    score = "n/d" if result.score is None else f"{result.score:.4f}".replace(".", ",")
    lines = [
        f"Verificação {'ACEITA' if result.accepted else 'REJEITADA'}: {result.message.split(': ', 1)[-1]}",
        f"Escore protegido: {score} (limiar " + f"{result.threshold:.4f}".replace(".", ",")
        + f"; comparação {'casou' if result.matched else 'não casou'})",
        f"Estado na cadeia: {result.status}, versão {result.version}; integridade do template: "
        + {True: "confere", False: "NÃO confere", None: "não verificada"}[result.integrity_ok],
    ]
    _emit(args, result.to_dict(), lines + _timing_lines(result.timings, result.chain))
    return 0 if result.accepted else 2


def _cmd_revoke(cfg, args) -> int:
    service = _service(cfg, args, load_model=False)  # revogar não processa imagem
    result = service.revoke(args.user)
    lines = [
        f"Template revogado (versão {result.version}); {result.deleted_templates} registro(s) apagado(s) "
        "do repositório fora da cadeia." + (" Revogação enviada pelo titular." if result.by_holder else ""),
    ]
    _emit(args, result.to_dict(), lines + _timing_lines(result.timings, result.chain))
    return 0


def _cmd_reissue(cfg, args) -> int:
    image = _image(args)
    service = _service(cfg, args)
    result = service.reissue(args.user, image)
    payload = result.to_dict(include_token=not args.token_file)
    lines = [
        f"Template reemitido: versão {result.previous_version} -> {result.version}. O token anterior deixou de valer.",
        f"Compromisso na cadeia: {result.template_hash}",
    ]
    if args.token_file:
        _write_token(Path(args.token_file), result.token)
        payload["token_file"] = str(Path(args.token_file).expanduser())
        lines.append(f"NOVO token do usuário gravado em {payload['token_file']}.")
    else:
        lines.append(f"NOVO token do usuário (guarde-o): {result.token.hex()}")
    _emit(args, payload, lines + _timing_lines(result.timings, result.chain))
    return 0


def _holder_text(holder) -> str:
    """Titular para exibição: o endereço, ou "nenhum" para ausente / endereço zero."""
    if holder is None:
        return "nenhum"
    try:
        return "nenhum" if int(str(holder), 16) == 0 else str(holder)
    except ValueError:
        return str(holder)


def _event_line(event: dict) -> str:
    name = event["event"]
    head = f"  bloco {event['block_number']:>4} | {name:<18}"
    if name == "VerificationLogged":
        return (
            f"{head} | casou={'sim' if event['matched'] else 'não'} aceita={'sim' if event['accepted'] else 'não'} "
            f"estado={event['status']} versão={event['version']}"
        )
    if name == "Reissued":
        return f"{head} | nova versão={event['version']} hash={event['new_template_hash'][:18]}..."
    line = f"{head} | versão={event.get('version')} hash={str(event.get('template_hash'))[:18]}..."
    if name == "Registered" and "holder" in event:
        line += f" titular={_holder_text(event['holder'])}"
    if name == "Revoked" and "by_holder" in event:
        line += f" pelo titular={'sim' if event['by_holder'] else 'não'}"
    return line


def _cmd_audit(cfg, args) -> int:
    from irisauth.protection.commitment import to_hex, user_id_hash
    from irisauth.protection.store import TemplateStore

    # A auditoria não precisa do modelo: só da cadeia e do repositório (sem chave).
    client = runtime.connect(cfg, args.port)
    uid = user_id_hash(args.user)
    record = client.get_record(uid)
    events = client.events(uid)
    from irisauth.protection.settings import store_path

    path = store_path(cfg)
    versions = TemplateStore(path).versions(uid) if path.is_file() else []
    payload = {
        "user_id_hash": to_hex(uid), "record": record.to_dict(), "events": events, "stored_versions": versions,
    }
    lines = [
        f"Usuário {to_hex(uid)}",
        f"Registro atual: estado {record.status}, versão {record.version}, hash {record.template_hash}, "
        f"titular {_holder_text(getattr(record, 'holder', None))}",
        f"Versões no repositório fora da cadeia: {versions or 'nenhuma'}",
        f"Trilha de auditoria ({len(events)} evento(s)):",
    ] + [_event_line(e) for e in events]
    _emit(args, payload, lines)
    return 0


def _demo_images(cfg, fold: int) -> tuple[Path, Path, Path]:
    """Duas imagens de uma classe do teste do fold e uma de outro indivíduo (cadastro, amostra, impostor).

    Os indivíduos vêm do bloco de TESTE do fold: o modelo do fold nunca os viu.
    """
    from irisauth.data import image_path, load_manifest, load_split

    manifest = load_manifest(cfg, "thousand")
    test_subjects = load_split(cfg, fold)["test_subjects"]
    rows = manifest[manifest["subject_id"].isin(test_subjects[:2])]
    classes = sorted(rows["class_id"].unique())
    own = rows[rows["class_id"] == classes[0]].sort_values("image_id")
    other = rows[rows["subject_id"] != own["subject_id"].iloc[0]].sort_values("image_id")
    if len(own) < 2 or other.empty:
        raise RuntimeError("o conjunto de teste não tem imagens suficientes para a demonstração")
    return (
        image_path(cfg, own["rel_path"].iloc[0]),
        image_path(cfg, own["rel_path"].iloc[1]),
        image_path(cfg, other["rel_path"].iloc[0]),
    )


def _cmd_demo(cfg, args) -> int:
    """Ciclo completo em um nó efêmero e um repositório temporário (nada persiste)."""
    import tempfile

    from irisauth.data import check_fold
    from irisauth.mvp.settings import experiment_port, mvp_fold
    from irisauth.protection.commitment import generate_user_id
    from irisauth.protection.crypto import TemplateCipher, generate_key
    from irisauth.protection.store import TemplateStore

    fold = check_fold(cfg, args.fold) if args.fold is not None else mvp_fold(cfg)
    enroll_img, probe_img, impostor_img = _demo_images(cfg, fold)
    port = args.port if args.port is not None else experiment_port(cfg)
    steps: list[dict] = []

    def show(title: str, result) -> None:
        payload = result.to_dict()
        payload["step"] = title
        steps.append(payload)
        if args.json:
            return
        if hasattr(result, "accepted"):
            score = "n/d" if result.score is None else f"{result.score:.3f}".replace(".", ",")
            outcome = (f"{'ACEITA' if result.accepted else 'REJEITADA'} (escore {score}; "
                       f"{result.message.split(': ', 1)[-1]})")
        else:
            outcome = "ok"
        gas = result.chain["gas_used"] if getattr(result, "chain", None) else "n/d"
        print(f"- {title}: {outcome} | gás {gas} | total {_fmt_ms(result.timings['total_ms'])}")

    with tempfile.TemporaryDirectory(prefix="irisauth_demo_") as tmp:
        store = TemplateStore(Path(tmp) / "templates.sqlite", TemplateCipher(generate_key()))
        with runtime.local_chain(cfg, port) as (node, client):
            service = _service(cfg, args, store=store, client=client)
            user = generate_user_id()
            if not args.json:
                print(f"Demonstração do MVP em {node.rpc_url} (contrato {client.address}); usuário {user}")
                print("Limiar de operação: " + f"{service.threshold:.4f}".replace(".", ",")
                      + f" ({service.threshold_info.get('operating_point')})")
            enrolled = service.enroll(user, enroll_img)
            show("cadastro", enrolled)
            show("verificação genuína (outra captura, token correto)", service.verify(user, probe_img, enrolled.token))
            show("verificação de impostor (outro indivíduo, token roubado)",
                 service.verify(user, impostor_img, enrolled.token))
            show("revogação", service.revoke(user))
            show("verificação após revogar (mesmo token)", service.verify(user, probe_img, enrolled.token))
            reissued = service.reissue(user, enroll_img)
            show("reemissão (novo token)", reissued)
            show("verificação com o NOVO token", service.verify(user, probe_img, reissued.token))
            show("verificação com o token ANTIGO", service.verify(user, probe_img, enrolled.token))
            trail = service.audit(user)
            if args.json:
                print(json.dumps({"steps": steps, "audit": trail.to_dict()}, indent=2, ensure_ascii=False, default=str))
            else:
                print(f"Trilha de auditoria ({len(trail.events)} evento(s)):")
                for event in trail.events:
                    print(_event_line(event))
        store.close()
    return 0


# ---------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m irisauth.mvp.cli",
        description="MVP de autenticação por íris com template cancelável (BioHashing) e registro em "
                    "blockchain local: cadastro, verificação, revogação, reemissão e auditoria.",
    )
    add_config_argument(parser)
    parser.add_argument("--fold", type=int,
                        help="índice do fold cujo modelo será usado (0 a n_folds - 1; padrão: e2.mvp.fold = 0); "
                             "NÃO é a semente do fold")
    parser.add_argument("--model-dir", help="diretório de um modelo treinado (substitui --fold)")
    parser.add_argument("--port", type=int, help="porta do nó local (padrão: a de chain.rpc_url)")
    parser.add_argument("--operating-point", help="ponto de operação do limiar: eer, fmr_0.01, fmr_0.001 "
                                                  "(padrão: e2.mvp.operating_point)")
    parser.add_argument("--threshold", type=float, help="limiar explícito do escore protegido (modelos provisórios)")
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), help="dispositivo do TensorFlow")
    parser.add_argument("--json", action="store_true", help="imprime o resultado em JSON")
    sub = parser.add_subparsers(dest="command", required=True, metavar="comando")

    def add(name: str, help_text: str, handler):
        item = sub.add_parser(name, help=help_text, description=help_text)
        item.set_defaults(handler=handler)
        return item

    p = add("calibrate", "calibra o limiar do template protegido nos dados de validação do fold", _cmd_calibrate)
    p.add_argument("--force", action="store_true", help="recalcula mesmo que já exista")
    p.add_argument("--all-folds", action="store_true", help="calibra todos os folds de protocol.folds")

    for name, text, handler in (
        ("node", "sobe o nó local e implanta o contrato em primeiro plano (Ctrl+C encerra)", _cmd_node),
        ("up", "sobe o nó local e implanta o contrato em segundo plano", _cmd_up),
    ):
        p = add(name, text, handler)
        p.add_argument("--mining", choices=("auto", "interval"), help="modo de mineração (padrão: chain.mining)")
        p.add_argument("--block-time-ms", type=int, help="intervalo entre blocos no modo interval")
    add("down", "encerra o nó local iniciado por `up`", _cmd_down)

    p = add("status", "mostra o nó, o contrato e, opcionalmente, o estado de um usuário", _cmd_status)
    p.add_argument("--user", help="identificador pseudônimo do usuário")

    p = add("enroll", "cadastra um usuário a partir de uma imagem de íris", _cmd_enroll)
    p.add_argument("--image", required=True, help="arquivo de imagem (infravermelho próximo, tons de cinza)")
    p.add_argument("--user", help="identificador PSEUDÔNIMO (sorteado se omitido; nunca use dado pessoal)")
    p.add_argument("--token-file", help="grava o token do usuário neste arquivo (0600) em vez de imprimi-lo")
    p.add_argument("--holder", help="conta (endereço 0x...) do titular, que também pode revogar o registro "
                                    "(padrão: sem titular)")
    p.add_argument("--start-node", action="store_true", help="sobe o nó local se nenhum estiver no ar")

    p = add("verify", "verifica uma amostra contra o template do usuário e registra a tentativa", _cmd_verify)
    p.add_argument("--user", required=True, help="identificador pseudônimo alegado")
    p.add_argument("--image", required=True, help="arquivo de imagem da amostra")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--token", help="token do usuário em hexadecimal (64 dígitos)")
    group.add_argument("--token-file", help="arquivo com o token em hexadecimal")
    p.add_argument("--start-node", action="store_true", help="sobe o nó local se nenhum estiver no ar")

    p = add("revoke", "revoga o template do usuário (cadeia) e apaga o template fora da cadeia", _cmd_revoke)
    p.add_argument("--user", required=True, help="identificador pseudônimo do usuário")

    p = add("reissue", "emite um novo template com um novo token", _cmd_reissue)
    p.add_argument("--user", required=True, help="identificador pseudônimo do usuário")
    p.add_argument("--image", required=True, help="arquivo de imagem para o novo template")
    p.add_argument("--token-file", help="grava o NOVO token neste arquivo (0600) em vez de imprimi-lo")

    p = add("audit", "imprime a trilha de auditoria do usuário registrada na cadeia", _cmd_audit)
    p.add_argument("--user", required=True, help="identificador pseudônimo do usuário")

    add("demo", "executa o ciclo completo em um nó efêmero (nada persiste)", _cmd_demo)
    return parser


@cli_errors
def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging("WARNING" if args.command not in ("calibrate", "node") else "INFO")
    cfg = load_config(args.config)
    if is_smoke(cfg) and args.command not in ("node", "down") and not args.json:
        print(f"[{SMOKE_NOTICE}]", file=sys.stderr)
    try:
        return int(args.handler(cfg, args))
    except LookupError as exc:  # limiar/versão/usuário inexistente: mensagem curta
        raise RuntimeError(str(exc)) from exc


if __name__ == "__main__":
    raise SystemExit(main())
