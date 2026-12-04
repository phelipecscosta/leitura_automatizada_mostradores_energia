"""Comando de linha do produto (E08; D4; ET8). O trabalho fica no serviço do motor.

    meter-reader analisar --fotos <pasta> --base <BaseExtracao_DDMMAAAA_Dia.csv>
                          [--parametros <planilha.xlsx>] [--complementar]
                          [--perfil auto|cpu|gpu]
    meter-reader calibrar
    meter-reader modelo-parametros --saida <arquivo.xlsx>

"analisar" usa o plano gravado para esta máquina, ou calibra na primeira vez (P-b).
"--perfil cpu" e "--perfil gpu" forçam o dispositivo (ensaio de paridade, T8.7).
"calibrar" refaz a medição. A sequência do processamento está em meter_reader.service.

Códigos de saída: 0 concluído; 2 entrada ou configuração inválida;
3 lote já processado sem --complementar. As mensagens de erro são as mesmas
que a interface exibe e não mostram valores do cliente.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from meter_reader import service
from meter_reader.config import (ConfigError, get_detector_artifact, get_output_dir,
                                 get_reader_artifact, get_triage_artifact)
from meter_reader.control_sheet import ControlFileError
from meter_reader.detections import DetectionsFileError
from meter_reader.detector import DetectorArtifactError
from meter_reader.extraction import ExtractionFileError
from meter_reader.parameters import (TEMPLATE_NAME, ParametersFileError, load_parameters,
                                     write_template)
from meter_reader.reader_model import ReaderArtifactError
from meter_reader.service import AlreadyProcessedError, Engine, InputError
from meter_reader.triage import TriageArtifactError

EXIT_OK, EXIT_INPUT, EXIT_ALREADY_PROCESSED = 0, 2, 3
ALREADY_PROCESSED_HINT = "Para continuar, repita o comando com --complementar."

_ERRORS = (ConfigError, ExtractionFileError, ControlFileError, DetectionsFileError,
           ParametersFileError, TriageArtifactError, DetectorArtifactError,
           ReaderArtifactError, InputError)


def build_engine() -> Engine:
    """Motor do produto, com os artefatos indicados na configuração."""
    triage, detector, reader = (get_triage_artifact(), get_detector_artifact(),
                                get_reader_artifact())
    return Engine(lambda device: service.load_product_stages(device, triage, detector, reader),
                  service.product_versions())


def _print_progress(done: int, message: str) -> None:
    # Fotos: uma linha a cada 250; as demais mensagens (calibração, gravação), sempre
    if not message.startswith("Foto ") or done % 250 == 0:
        print(message, flush=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="meter-reader",
                                     description="Leitura automatizada de medidores de energia.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("analisar", help="Analisa as fotos de um lote.")
    run.add_argument("--fotos", required=True, type=Path, help="Pasta com as fotos do lote.")
    run.add_argument("--base", required=True, type=Path,
                     help="Arquivo BaseExtracao_DDMMAAAA_Dia.csv do lote.")
    run.add_argument("--parametros", type=Path, default=None,
                     help="Planilha de Parâmetros (.xlsx), opcional.")
    run.add_argument("--complementar", action="store_true",
                     help="Processa as fotos restantes de um lote já processado.")
    run.add_argument("--perfil", choices=("auto", "cpu", "gpu"), default="auto",
                     help="auto: o mais rápido medido nesta máquina; cpu ou gpu: forçado.")
    commands.add_parser("calibrar", help="Mede de novo o desempenho desta máquina.")
    template = commands.add_parser("modelo-parametros",
                                   help="Grava o modelo vazio da planilha de Parâmetros.")
    template.add_argument("--saida", type=Path, default=Path(TEMPLATE_NAME),
                          help="Arquivo .xlsx a gravar.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada do comando meter-reader."""
    args = _parser().parse_args(argv)
    if args.command == "modelo-parametros":
        try:
            print(f"Modelo gravado em {write_template(args.saida)}")
        except ParametersFileError as exc:
            print(f"Erro: {exc}", file=sys.stderr)
            return EXIT_INPUT
        return EXIT_OK
    start = time.perf_counter()
    try:
        if args.command == "calibrar":
            plan = build_engine().plan(force=True, progress=_print_progress)
            print(f"Plano gravado: {service.describe_plan(plan)}")
            return EXIT_OK
        parameters = None if args.parametros is None else load_parameters(args.parametros)
        output_root = get_output_dir()
        engine = build_engine()
        plan = engine.plan(args.perfil, progress=_print_progress)
        print(f"Plano: {service.describe_plan(plan)}")
        result = service.analyze(args.fotos, args.base, complementary=args.complementar,
                                 output_root=output_root, engine=engine, plan=plan,
                                 parameters=parameters, progress=_print_progress)
    except AlreadyProcessedError as exc:
        print(f"{exc}\n{ALREADY_PROCESSED_HINT}", file=sys.stderr)
        return EXIT_ALREADY_PROCESSED
    except _ERRORS as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return EXIT_INPUT
    elapsed = time.perf_counter() - start
    print(result.feedback)
    print(f"\nPerfil: {result.profile}. Tempo total: {elapsed:.1f} s "
          f"({result.ms_per_image:.0f} ms por imagem no processamento)".replace(".", ","))
    return EXIT_OK

if __name__ == "__main__":
    # python -m meter_reader.cli: usado pelo instalador para calibrar (T9.5, C-a)
    sys.exit(main())
