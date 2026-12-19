"""Errores del pipeline y códigos de salida asociados."""


class PipelineError(Exception):
    """Fallo de ejecución. El CLI termina con código 1."""


class ConfigError(PipelineError):
    """Configuración o invocación inválida. El CLI termina con código 2."""


class IngestError(PipelineError):
    """No se pudo abrir ni descargar el video de entrada."""


class StageError(PipelineError):
    """Una etapa no pudo leer sus insumos o escribir sus artefactos."""
