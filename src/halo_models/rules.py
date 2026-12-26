"""Checks that run before starting services: ports, LLM group and NPU capacity."""
from __future__ import annotations

from .config import Config, Service


class RuleError(Exception):
    pass


def check_start(cfg: Config, running: list[Service], wanted: list[Service]) -> None:
    """Raise RuleError if starting `wanted` alongside `running` would break a rule.

    Services already running are skipped, so `halo up` is safe to repeat."""
    new = [s for s in wanted if s not in running]
    after = running + new

    by_port: dict[int, Service] = {}
    for svc in after:
        other = by_port.get(svc.port)
        if other:
            hint = (f"; use `halo switch {svc.name}`" if svc.group and svc.group == other.group
                    and other in running else "")
            raise RuleError(f"{svc.name} and {other.name} both use port {svc.port}{hint}")
        by_port[svc.port] = svc

    groups: dict[str, Service] = {}
    for svc in after:
        if svc.group:
            other = groups.get(svc.group)
            if other:
                raise RuleError(f"only one {svc.group!r} service runs at a time: {other.name} and {svc.name}")
            groups[svc.group] = svc

    used = sum(s.npu_contexts for s in after)
    if used > cfg.npu_contexts:
        names = ", ".join(f"{s.name} ({s.npu_contexts})" for s in after if s.npu_contexts)
        raise RuleError(f"the NPU fits {cfg.npu_contexts} contexts; {names} would need {used}")
