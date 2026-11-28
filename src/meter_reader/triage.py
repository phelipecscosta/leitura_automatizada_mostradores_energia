"""Triagem de cinco classes do produto (spec v13, 2.5, itens 5 a 8; E65; revisão R6).

O modelo do produto é o C4: 3 redes MobileNetV3-Large (uma por semente), cada
uma com 12 saídas de grupo. As saídas são combinadas pela média dos logits e
divididas pela temperatura (E31, E32); as probabilidades dos grupos são
somadas por classe do produto (TRIAGE_GROUP_CLASS) e o escore de rejeição é a
soma das três classes rejeitáveis.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from meter_reader.contracts import (PRODUCT_CLASSES, TRIAGE_GROUP_CLASS, TRIAGE_GROUPS,
                                    TRIAGE_REJECTIONS, Rejection)
from meter_reader.machine import exact_gpu_math
from meter_reader.preprocess import preprocess

REJECTABLE_CLASSES = ("indeterminado", "multiplos", "outros")
_REJECTABLE = [PRODUCT_CLASSES.index(c) for c in REJECTABLE_CLASSES]

# Matriz (12 grupos × 5 classes) com 1 onde o grupo pertence à classe:
# P(classes) = P(grupos) @ matriz
_GROUP_TO_CLASS = torch.zeros(len(TRIAGE_GROUPS), len(PRODUCT_CLASSES))
_GROUP_TO_CLASS[torch.arange(len(TRIAGE_GROUPS)), torch.tensor(TRIAGE_GROUP_CLASS)] = 1.0


class MobileNetTriageNet(nn.Module):
    """MobileNetV3-Large inteira e uma camada linear de 12 saídas (rede do C2 e do C4).

    `pretrained` só é usado no treino (pesos do ImageNet como ponto de partida);
    no produto, os pesos vêm do artefato da triagem.
    """

    def __init__(self, n_outputs: int = len(TRIAGE_GROUPS), pretrained: bool = False) -> None:
        super().__init__()
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        self.backbone = mobilenet_v3_large(weights=weights).features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(960, n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.backbone(x)).flatten(1))


class TriageEnsemble(nn.Module):
    """Média dos logits das redes, dividida pela temperatura: logits de grupo calibrados."""

    def __init__(self, nets: list[nn.Module], temperature: float) -> None:
        super().__init__()
        if not nets or temperature <= 0:
            raise ValueError("É preciso ao menos uma rede e uma temperatura positiva.")
        self.nets = nn.ModuleList(nets)
        self.register_buffer("temperature", torch.tensor(float(temperature)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.stack([net(x) for net in self.nets]).mean(dim=0)
        return logits / self.temperature


def class_probs(group_logits: torch.Tensor) -> torch.Tensor:
    """(n, 12) logits de grupo calibrados -> (n, 5) probabilidades das classes do produto."""
    return torch.softmax(group_logits, dim=1) @ _GROUP_TO_CLASS.to(group_logits)


def rejection_score(probs: torch.Tensor) -> torch.Tensor:
    """P(rejeitável) = P(indeterminado) + P(múltiplos) + P(outros) (spec 2.5, item 8)."""
    return probs[:, _REJECTABLE].sum(dim=1)


def rejection_destination(probs: torch.Tensor) -> list[str]:
    """Classe de destino de cada foto rejeitada: a maior das três rejeitáveis."""
    best = probs[:, _REJECTABLE].argmax(dim=1)
    return [REJECTABLE_CLASSES[i] for i in best.tolist()]



# ---------------------------------------------------------------------
# Artefato da triagem: as 3 redes, a temperatura e o limiar num arquivo (E32)
# ---------------------------------------------------------------------

ARTIFACT_FORMAT = 1


# SHA-256 do único artefato aceito por esta versão do produto (D3; E01, E66).
# Fica no código, e não no .env, para que trocar o arquivo não baste para
# trocar o modelo. Muda junto com o artefato, num commit próprio.
PRODUCT_TRIAGE_SHA256 = "ee4fc0309027bd5ce0444f7270e17c562d5342531eb5fe06aadc2c77bad8a375"


class TriageArtifactError(ValueError):
    """Artefato da triagem inválido, alterado ou incompatível com este produto."""


METER_TYPES = ("digital", "ciclometrico")
_METER_TYPES = [PRODUCT_CLASSES.index(c) for c in METER_TYPES]


@dataclass(frozen=True)
class TriageResult:
    """Decisão da triagem para uma foto (spec 2.5, itens 5 a 8)."""

    class_probs: tuple[float, ...]   # probabilidades calibradas, na ordem de PRODUCT_CLASSES
    score: float                     # P(rejeitável)
    rejection: Rejection | None      # par status e motivo; None: segue para o detector
    meter_type: str | None           # se segue: o tipo mais provável (digital ou ciclométrico)


@dataclass(frozen=True)
class TriageModel:
    """Modelo carregado: o conjunto calibrado e o limiar do escore de rejeição."""

    ensemble: TriageEnsemble
    threshold: float
    info: dict = field(default_factory=dict)  # procedência gravada no artefato
    device: str = "cpu"  # "cuda" no perfil GPU (E06; ET8, T8.4a)

    def decide(self, group_logits: torch.Tensor) -> list[TriageResult]:
        """Decisões a partir dos logits de grupo calibrados (n, 12)."""
        probs = class_probs(group_logits)
        scores = rejection_score(probs)
        destinations = rejection_destination(probs)
        types = probs[:, _METER_TYPES].argmax(dim=1).tolist()
        results = []
        for p, score, dest, t in zip(probs.tolist(), scores.tolist(), destinations, types):
            rejected = score >= self.threshold
            results.append(TriageResult(
                class_probs=tuple(p), score=score,
                rejection=TRIAGE_REJECTIONS[dest] if rejected else None,
                meter_type=None if rejected else METER_TYPES[t]))
        return results

    def predict(self, path: Path) -> TriageResult:
        """Uma foto em disco: realce fixo, resolução nativa, as 3 redes e a decisão."""
        x = preprocess(Path(path)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self.decide(self.ensemble(x).cpu())[0]


def load_triage(path: Path, expected_sha256: str | None = None,
                device: str = "cpu") -> TriageModel:
    """Carrega o artefato do C4, conferindo o SHA-256 (se informado) e o contrato. Na GPU,
    as contas são feitas sem TF32, para dar as mesmas decisões da CPU (E33, E66)."""
    path = Path(path)
    if expected_sha256 is not None:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
            raise TriageArtifactError("O artefato da triagem não corresponde ao SHA-256 esperado.")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("formato") != ARTIFACT_FORMAT:
        raise TriageArtifactError("Formato de artefato da triagem desconhecido.")
    if tuple(data["grupos"]) != TRIAGE_GROUPS:
        raise TriageArtifactError("As saídas do artefato não seguem a ordem TRIAGE_GROUPS.")
    nets = []
    for state in data["redes"]:
        net = MobileNetTriageNet()
        net.load_state_dict(state)
        nets.append(net)
    if device != "cpu":
        exact_gpu_math()
    ensemble = TriageEnsemble(nets, data["temperatura"]).eval().to(device)
    return TriageModel(ensemble, float(data["limiar"]), dict(data["info"]), device)
