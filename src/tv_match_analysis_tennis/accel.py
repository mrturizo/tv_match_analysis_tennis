"""Disponibilidad de GPU. El único criterio es ``torch.cuda.is_available()``."""

try:
    import torch
except ImportError:
    torch = None


def torch_installed() -> bool:
    """True cuando el intérprete puede importar torch."""

    return torch is not None


def cuda_available() -> bool:
    """True solo cuando torch está instalado y CUDA responde."""

    if torch is None:
        return False
    return bool(torch.cuda.is_available())


def preferred_device() -> str:
    """Dispositivo genérico para backends que aceptan ``cpu`` o ``cuda``."""

    if cuda_available():
        return "cuda"
    return "cpu"
