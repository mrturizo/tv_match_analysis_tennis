"""Resuelve el nombre declarado en la configuración a una implementación."""

from collections.abc import Callable


class Registry[Impl, Cfg]:
    """Mapa de nombre a fábrica. Las fábricas reciben la configuración de su etapa."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[[Cfg], Impl]] = {}

    def register(self, name: str, factory: Callable[[Cfg], Impl]) -> None:
        if not name:
            raise ValueError("implementation name is empty")
        if name in self._factories:
            raise ValueError(f"implementation already registered: {name}")
        self._factories[name] = factory

    def create(self, name: str, config: Cfg) -> Impl:
        try:
            factory = self._factories[name]
        except KeyError as exc:
            known = ", ".join(self.names()) or "(none)"
            raise KeyError(f"unknown implementation {name!r}; known: {known}") from exc
        return factory(config)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))
