from collections import deque
from time import perf_counter

import numpy as np
from fastapi import Request, Response
from starlette.middleware.base import RequestResponseEndpoint

# их дергает healthcheck и сам мониторинг, в статистику не берем
ne_schitaem=['/health', "/stats"]

vsego_vyzovov = 0
kolichestvo_oshibok_servisa=0
vremya_otvetov: deque[float] = deque(maxlen = 10000)


def zapisat_vyzov(start: float,kod_otveta: int) -> None:
    global vsego_vyzovov, kolichestvo_oshibok_servisa
    proshlo = (perf_counter()-start) * 1000
    vremya_otvetov.append(proshlo)
    vsego_vyzovov += 1
    if kod_otveta>=400:
        kolichestvo_oshibok_servisa = kolichestvo_oshibok_servisa+1


async def schitat_zaprosy(request: Request, call_next: RequestResponseEndpoint) -> Response:
    if request.url.path in ne_schitaem:
        return await call_next(request)

    start=perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        # упало без обработки, это тоже ошибка
        zapisat_vyzov(start, 500)
        raise
    zapisat_vyzov(start,response.status_code)
    return response


def poschitat_statistiku() -> dict[str, float | None]:
    p50 = None
    p95=None
    p99 = None
    if len(vremya_otvetov) > 0:
        kvantili = np.percentile(list(vremya_otvetov), [50,95, 99])
        p50 = float(kvantili[0])
        p95 = float(kvantili[1])
        p99=float( kvantili[2])

    return {
        "calls": vsego_vyzovov,
        'errors': kolichestvo_oshibok_servisa,
        "p50_ms": p50,
        "p95_ms": p95,
        'p99_ms': p99,
    }
