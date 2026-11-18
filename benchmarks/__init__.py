"""Registro dos benchmarks. Para adicionar um dataset: crie `benchmarks/<nome>/` com uma subclasse
de `core.benchmark.Benchmark` e registre-a aqui."""
from core.benchmark import Benchmark

from .averitec import AVeriTeC
from .climatefever import ClimateFEVER
from .fever import FEVER
from .liar import LIAR
from .scifact import SciFact
from .vitaminc import VitaminC

REGISTRY = {b.name: b for b in (AVeriTeC, FEVER, LIAR, SciFact, VitaminC, ClimateFEVER)}


def get_benchmark(name: str) -> Benchmark:
    if name not in REGISTRY:
        raise KeyError(f"dataset '{name}' desconhecido. Disponíveis: {', '.join(REGISTRY)}")
    return REGISTRY[name]()
