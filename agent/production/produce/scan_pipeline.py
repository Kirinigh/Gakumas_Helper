"""将已截取的编成帧交给单个识别线程，设备操作仍在调用线程。

队列容量和退出行为对照 matto49/hiro-gakumas-hero df0d2ae9
produce/scan_pipeline.py（AGPL-3.0-or-later）。
"""

import os
from threading import Event, BoundedSemaphore
from contextvars import copy_context
from concurrent.futures import Future, ThreadPoolExecutor

QUEUE_SIZE = 8


def enabled() -> bool:
    return os.getenv('HIRO_SCAN_PIPELINE', '1').strip().lower() not in {'off', 'no', 'false', '0'}


class ScanQueue:
    """单个正在处理的作业外，最多在内存中保留 maxsize 份待处理图像。"""

    def __init__(self, maxsize=QUEUE_SIZE):
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='formation-ocr')
        self._slots = BoundedSemaphore(maxsize + 1) if maxsize > 0 else None
        self._stop = Event()

    def start(self):
        # Executor 在第一次提交时按需启动线程。
        return self

    __enter__ = start

    def __exit__(self, exc_type, *_):
        self.close(cancel_pending=exc_type is not None)

    def submit(self, read, *args) -> Future:
        if self._slots:
            self._slots.acquire()
        try:
            # 识别器和图库按当前 Maa 任务绑定，各作业使用各自提交时的上下文。
            future = self._pool.submit(copy_context().run, read, *args)
        except BaseException:
            if self._slots:
                self._slots.release()
            raise
        if self._slots:
            future.add_done_callback(lambda _: self._slots.release())
        return future

    def close(self, *, cancel_pending=False):
        if cancel_pending:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._stop.set()
        self._pool.shutdown(wait=True)
