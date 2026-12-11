"""Process pool setup shared by simulation evaluators."""

import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor


def spawn_pool(
    workers: int,
    *,
    initializer: Callable[..., None] | None = None,
    initargs: tuple[object, ...] = (),
) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initializer,
        initargs=initargs,
    )
