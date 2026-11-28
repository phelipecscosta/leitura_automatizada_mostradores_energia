"""Ensaio do MVP no lote 22/05 pela janela (ET8, T8.7).

Responde à Pergunta da ET8 com quatro conferências, todas na pasta de trabalho
(`ensaio_2205_et8/`), fora dos repositórios e da pasta de dados:

1. Execução pela janela, sem Parâmetros, comparada foto a foto com a planilha do
   ensaio da ET6c (`ensaio_2205/`, gerada pelo comando antes da ET8).
2. Execução pela janela com uma planilha de Parâmetros de teste, comparada com o
   resultado previsto à parte: as regras do filtro (item 9) e do validador 13.4 são
   aplicadas aqui, de forma independente, sobre a execução 1.
3. Execução forçada na GPU (comando), comparada com a execução 1.
4. Coerência da planilha com as pastas e com o histórico, depois de um ciclo de
   verificação e de auditoria.

Comandos, a partir da raiz do repositório do produto:
    python -m training.mvp_rehearsal preparar <nome>      # cópia nova das fotos
    python -m training.mvp_rehearsal parametros <nome>    # planilha de teste e previsão
    python -m training.mvp_rehearsal comparar <a> <b>     # referencia, esperado ou <nome>
    python -m training.mvp_rehearsal coerencia <nome>     # planilha x pastas x histórico
    python -m training.mvp_rehearsal diagnosticar <a> <b> # em que estágio as decisões mudam
    python -m training.mvp_rehearsal limpar

[Dados sensíveis] As cópias, a planilha de Parâmetros de teste (números de medidor) e a
previsão (nomes de fotos) ficam só na pasta de trabalho. Só contagens são exibidas.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

FOLDER = "ensaio_2205_et8"
REFERENCE_FOLDER = "ensaio_2205"
PARAMETERS_NAME = "parametros_teste.xlsx"
EXPECTED_NAME = "esperado_parametros.json"

COLUMNS = ("Tipo do medidor", "Numero do medidor", "Funcao", "Posicao do medidor lida",
           "Status", "Motivo")
APPROVED = "Processada com sucesso"
NEEDS_REVIEW = "Necessita de verificação"
NOT_PROCESSED = "Não processada"
NOT_IN_PARAMETERS = "Não listado na tabela fornecida com os parâmetros"
HIGH_CRITICALITY = "Cliente de alta criticidade"
OUT_OF_PARAMETERS = "Leitura fora dos Parâmetros"
# Status que saem antes do filtro de Parâmetros (spec 2.5, itens 2.3, 2.4, 6 e 7)
BEFORE_FILTER = {"Rejeitada - Corrompida", "Rejeitada - Não listada em BaseExtracao",
                 "Rejeitada - Outros", "Rejeitada - Múltiplos medidores"}
# A triagem e a segunda porta do detector dão o mesmo status e motivo: a foto fica
# ambígua (antes ou depois do filtro) e o medidor dela não é escolhido para sair
AMBIGUOUS = ("Rejeitada - Baixa qualidade", "Indeterminação do tipo de medidor")
NAN = "NAN"


# ---------------------------------------------------------------------
# Planilhas, lidas pelo cabeçalho (a da ET6c não tem as colunas da ET8)
# ---------------------------------------------------------------------


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).strip()


def read_sheet(path: Path) -> dict[str, dict[str, str]]:
    """Foto -> coluna -> texto, da aba Controle (ou da primeira aba)."""
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook["Controle"] if "Controle" in workbook.sheetnames else workbook.worksheets[0]
        rows = sheet.iter_rows(values_only=True)
        header = [_text(v) for v in next(rows)]
        out = {}
        for values in rows:
            cells = {name: _text(v) for name, v in zip(header, values)}
            if cells.get("Foto do medidor"):
                out[cells["Foto do medidor"]] = cells
        return out
    finally:
        workbook.close()


def compare(left: dict, right: dict) -> dict:
    """Contagens da comparação foto a foto, nas colunas que os dois lados têm.
    Um valor None à direita (previsão) não é comparado."""
    common = sorted(set(left) & set(right))
    columns = [c for c in COLUMNS
               if any(c in left[p] for p in common) and any(c in right[p] for p in common)]
    by_column, transitions, photos_with_diff = Counter(), Counter(), 0
    for photo in common:
        differs = False
        for c in columns:
            expected = right[photo].get(c)
            if expected is None or c not in left[photo]:
                continue
            if left[photo][c] != expected:
                by_column[c] += 1
                differs = True
        if differs:
            photos_with_diff += 1
            transitions[(left[photo].get("Status", ""), right[photo].get("Status") or "")] += 1
    return {"comparadas": len(common), "so_na_primeira": len(set(left) - set(right)),
            "so_na_segunda": len(set(right) - set(left)), "colunas": columns,
            "fotos_com_divergencia": photos_with_diff,
            "divergencias_por_coluna": dict(by_column),
            "status_primeira_para_segunda": {f"{a} -> {b}": n for (a, b), n in transitions.items()}}


# ---------------------------------------------------------------------
# Parâmetros de teste e previsão independente (spec 2.5, itens 9 e 13.4)
# ---------------------------------------------------------------------


def _bucket(meter: str) -> int:
    """0 a 9, estável e sem depender da ordem dos medidores."""
    return hashlib.sha256(meter.encode("utf-8")).digest()[0] % 10


def build_parameters(rows: dict[str, dict], expected_meter: dict[str, str]) -> list[tuple]:
    """Linhas da planilha de teste: cerca de 10% dos medidores fora dela, 10% com
    criticidade A e 10% com a última leitura acima da leitura aprovada."""
    photos_by_meter: dict[str, list[str]] = {}
    for photo, meter in expected_meter.items():
        photos_by_meter.setdefault(meter, []).append(photo)
    out = []
    for meter in sorted(photos_by_meter):
        if not (meter.isalnum() and meter.isascii()):
            continue  # a planilha recusaria: o medidor fica fora dela
        photos = [rows[p] for p in photos_by_meter[meter] if p in rows]
        ambiguous = any((r["Status"], r["Motivo"]) == AMBIGUOUS for r in photos)
        bucket = _bucket(meter)
        if bucket == 0 and not ambiguous:
            continue  # fora da planilha: "Não processada"
        readings = [int(r["Posicao do medidor lida"]) for r in photos
                    if r["Status"] == APPROVED]
        if bucket == 1:
            out.append((meter, "A", 0, 10**9))
        elif bucket == 2 and readings:
            low = max(readings) + 1
            out.append((meter, "B", low, low + 1000))
        else:
            out.append((meter, "B", 0, 10**9))
    return out


def predict(rows: dict[str, dict], expected_meter: dict[str, str],
            parameters: dict[str, tuple[str, int, int]]) -> dict[str, dict]:
    """Planilha prevista com os Parâmetros, a partir da execução sem eles. None: coluna
    que a previsão não sabe (o tipo das não processadas vem da triagem)."""
    out = {}
    for photo, row in rows.items():
        new = dict(row)
        meter = expected_meter.get(photo)
        entry = parameters.get(meter) if meter is not None else None
        if meter is not None and row["Status"] not in BEFORE_FILTER and entry is None:
            if (row["Status"], row["Motivo"]) == AMBIGUOUS:
                new = {c: None for c in COLUMNS}  # não sabemos se saiu antes do filtro
            else:
                new.update({"Status": NOT_PROCESSED, "Motivo": NOT_IN_PARAMETERS,
                            "Numero do medidor": NAN, "Funcao": NAN,
                            "Posicao do medidor lida": NAN, "Tipo do medidor": None})
        elif entry is not None and row["Status"] == APPROVED:
            criticality, last, maximum = entry
            reading = int(row["Posicao do medidor lida"])
            if criticality == "A":
                new.update({"Status": NEEDS_REVIEW, "Motivo": HIGH_CRITICALITY})
            elif not last <= reading <= maximum:
                new.update({"Status": NEEDS_REVIEW, "Motivo": OUT_OF_PARAMETERS})
        out[photo] = new
    return out


# ---------------------------------------------------------------------
# Comandos
# ---------------------------------------------------------------------


def _root() -> Path:
    from meter_reader.config import get_work_dir
    return get_work_dir() / FOLDER


def _run_sheet(name: str) -> Path:
    if name == "referencia":
        from meter_reader.config import get_work_dir
        base = get_work_dir() / REFERENCE_FOLDER / "saida"
    else:
        base = _root() / name / "saida"
    found = sorted(base.glob("*/Controle_*.xlsx"))
    if len(found) != 1:
        raise SystemExit(f"Planilha de controle de \"{name}\" não encontrada.")
    return found[0]


def _expected_meters(sheet: Path) -> dict[str, str]:
    """Foto -> número do medidor esperado, pela cópia do BaseExtracao do lote."""
    from meter_reader.extraction import read_extraction
    from meter_reader.folders import system_dir
    copies = sorted(system_dir(sheet.parent).glob("BaseExtracao_*.csv"))
    if not copies:
        raise SystemExit("Cópia do BaseExtracao não encontrada em \"Arquivos do sistema\".")
    return {r.photo_name: r.expected_meter_number for r in read_extraction(copies[-1]).rows}


def prepare(name: str) -> None:
    from training.group_dataset import LABEL_VERSIONS, load_group_photos
    from training.reader_rehearsal import LOT, _lot_dir

    work = _root() / name
    if work.exists():
        raise SystemExit(f"\"{name}\" já existe: use outro nome ou rode 'limpar'.")
    source = _lot_dir(load_group_photos(LABEL_VERSIONS["r4"]))
    photos, out = work / "fotos", work / "saida"
    photos.mkdir(parents=True)
    out.mkdir()
    files = [f for f in source.iterdir() if f.is_file() and (
        f.suffix.lower() in (".jpg", ".jpeg", ".png") or f.name.startswith("BaseExtracao_"))]
    for f in files:
        shutil.copy2(f, photos / f.name)  # cópia: a pasta de dados nunca muda
    base = sorted(photos.glob("BaseExtracao_*.csv"))[0]
    print(f"Copiados {len(files) - 1} arquivos de imagem e o BaseExtracao (lote {LOT}).")
    print("\nPela janela, no mesmo terminal:")
    print(f'$env:METER_READER_OUTPUT_DIR = "{out}"; meter-reader-app')
    print(f"  Pasta das fotos: {photos}\n  BaseExtracao: {base}")
    print("\nPelo comando (GPU):")
    print(f'$env:METER_READER_OUTPUT_DIR = "{out}"; '
          f'meter-reader analisar --fotos "{photos}" --base "{base}" --perfil gpu')


def make_parameters(name: str) -> None:
    from openpyxl import Workbook

    from meter_reader.parameters import COLUMNS as PARAMETER_COLUMNS
    from meter_reader.parameters import SHEET, validate_parameters

    sheet = _run_sheet(name)
    rows, meters = read_sheet(sheet), _expected_meters(sheet)
    workbook = Workbook()
    ws = workbook.active
    ws.title = SHEET
    ws.append(PARAMETER_COLUMNS)
    for meter, criticality, last, maximum in build_parameters(rows, meters):
        ws.append([meter, criticality, last, maximum])
        ws.cell(ws.max_row, 1).number_format = "@"  # o número do medidor como texto (Z-b)
    path = _root() / PARAMETERS_NAME
    workbook.save(path)
    checked = validate_parameters(path)  # a mesma validação da janela
    if not checked.valid:
        raise SystemExit("A planilha de teste ficou inválida: " + "; ".join(checked.problems))
    table = {m: (p.criticality, p.last_reading, p.max_reading)
             for m, p in checked.table.by_meter.items()}
    expected = predict(rows, meters, table)
    (_root() / EXPECTED_NAME).write_text(json.dumps(expected, ensure_ascii=False),
                                         encoding="utf-8")
    counts = Counter((r["Status"], r["Motivo"]) for r in expected.values() if r["Status"])
    print(f"Planilha de teste: {len(table)} medidores, em {FOLDER}/{PARAMETERS_NAME}.")
    print("Previsto à parte:")
    for reason in (NOT_IN_PARAMETERS, HIGH_CRITICALITY, OUT_OF_PARAMETERS):
        print(f"  {reason}: {sum(n for (_, r), n in counts.items() if r == reason)}")
    unknown = sum(1 for r in expected.values() if r["Status"] is None)
    print(f"  Fotos sem previsão (ambíguas, fora da comparação): {unknown}")


def _side(name: str) -> dict:
    if name == "esperado":
        data = json.loads((_root() / EXPECTED_NAME).read_text(encoding="utf-8"))
        return {p: r for p, r in data.items() if r["Status"] is not None}
    return read_sheet(_run_sheet(name))


def compare_runs(a: str, b: str) -> None:
    result = compare(_side(a), _side(b))
    for key, value in result.items():
        print(f"{key}: {value}")


def coherence(name: str) -> None:
    from meter_reader.control_sheet import read_control
    from meter_reader.folders import SYSTEM_FOLDER

    sheet = _run_sheet(name)
    lot = sheet.parent
    rows, executions = read_control(sheet)
    source = _root() / name / "fotos"
    wrong = 0
    for r in rows:
        folder = source if r.destination is None else lot.joinpath(*r.destination)
        wrong += not (folder / r.photo_name).exists()
    listed = {r.photo_name for r in rows}
    stray = sum(1 for f in lot.rglob("*") if f.is_file() and SYSTEM_FOLDER not in f.parts
                and f.parent != lot and f.name not in listed)
    print(f"Linhas: {len(rows)}; foto fora da pasta do seu status: {wrong}; "
          f"arquivos nas pastas do lote sem linha: {stray}")
    print("Revisão:", dict(Counter(r.review.value for r in rows if r.review is not None)))
    logs = sorted((lot / SYSTEM_FOLDER).glob("Historico_*.csv"))
    if logs:
        with logs[0].open(encoding="utf-8-sig", newline="") as handle:
            lines = list(csv.reader(handle, delimiter=";"))[1:]
        print("Histórico:", dict(Counter(line[2] for line in lines)))
    last = executions[-1]
    print("Última execução:", {"perfil": last.profile, "imagens": last.images,
                               "ms_por_imagem": round(last.ms_per_image, 1),
                               "maquina": last.machine, "threads": last.threads,
                               "fotos_simultaneas": last.workers,
                               "parametros": last.parameters})


def box_shift(a, b) -> float | None:
    """Maior deslocamento entre as coordenadas de duas caixas, em pixels (None: falta uma)."""
    if a is None or b is None:
        return None
    return max(abs(x - y) for x, y in zip(a, b))


def stage_of(a, b) -> str:
    """Primeiro estágio em que dois registros da mesma foto diferem (T8.7d)."""
    if a is None or b is None:
        return "sem_registro_em_um_lado"
    if a.meter_type != b.meter_type:
        return "tipo"
    for field in ("consumption", "serial"):
        fa, fb = getattr(a, field), getattr(b, field)
        if (fa.box is None) != (fb.box is None) or fa.field_class != fb.field_class:
            return f"{field}_caixa_escolhida"
    shifts = [box_shift(a.consumption.box, b.consumption.box),
              box_shift(a.serial.box, b.serial.box)]
    moved = max((s for s in shifts if s is not None), default=0.0)
    texts_differ = (a.consumption.text != b.consumption.text or a.serial.text != b.serial.text
                    or a.function_class != b.function_class)
    if moved > 0:
        size = "ate_0,5px" if moved <= 0.5 else "ate_2px" if moved <= 2 else "mais_de_2px"
        return f"caixa_deslocada_{size}_{'leitura_muda' if texts_differ else 'leitura_igual'}"
    return "mesma_caixa_leitura_muda" if texts_differ else "mesma_caixa_mesma_leitura"


def diagnose(a: str, b: str) -> None:
    from datetime import datetime

    from meter_reader.detections import detections_file_name, load_detections
    from meter_reader.folders import system_dir

    sheets = {n: _run_sheet(n) for n in (a, b)}
    records = {n: load_detections(system_dir(s.parent) / detections_file_name(
        datetime.strptime(s.parent.name, "%d%m%Y").date())) for n, s in sheets.items()}
    left, right = read_sheet(sheets[a]), read_sheet(sheets[b])
    differs = {p for p in set(left) & set(right)
               if any(left[p].get(c) != right[p].get(c) for c in COLUMNS)}
    photos = set(records[a]) | set(records[b])
    overall = Counter(stage_of(records[a].get(p), records[b].get(p)) for p in photos)
    among = Counter(stage_of(records[a].get(p), records[b].get(p)) for p in differs)
    print(f"Fotos com registro de detecção: {len(photos)}; com decisão diferente: {len(differs)}")
    print("Estágio, em todas as fotos com registro:", dict(overall.most_common()))
    print("Estágio, nas fotos com decisão diferente:", dict(among.most_common()))
    same_status = [p for p in differs if left[p]["Status"] == right[p]["Status"] == APPROVED]
    print("Aprovada nos dois lados, com coluna diferente:",
          dict(Counter(c for p in same_status for c in COLUMNS
                       if left[p].get(c) != right[p].get(c))))


def clean() -> None:
    root = _root()
    if not root.exists():
        print("Nada a apagar.")
        return
    shutil.rmtree(root)
    print(f"Pasta {FOLDER} apagada.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ensaio do MVP no lote 22/05 (T8.7).")
    parser.add_argument("comando", choices=["preparar", "parametros", "comparar", "coerencia",
                                            "diagnosticar", "limpar"])
    parser.add_argument("nomes", nargs="*")
    args = parser.parse_args()
    needed = {"preparar": 1, "parametros": 1, "comparar": 2, "coerencia": 1, "diagnosticar": 2,
              "limpar": 0}
    if len(args.nomes) != needed[args.comando]:
        parser.error(f"'{args.comando}' pede {needed[args.comando]} nome(s).")
    {"preparar": prepare, "parametros": make_parameters, "comparar": compare_runs,
     "coerencia": coherence, "diagnosticar": diagnose, "limpar": clean}[args.comando](*args.nomes)


if __name__ == "__main__":
    main()
