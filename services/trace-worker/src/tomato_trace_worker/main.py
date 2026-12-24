import asyncio
import logging
import signal

from tomato_shared import close_db, close_redis, init_db

from tomato_trace_worker.consumer import TraceConsumer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("tomato.trace_worker")


async def main() -> None:
    await init_db()
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    consumer = TraceConsumer()
    try:
        await consumer.run_forever(stop_event=stop_event)
    finally:
        await close_redis()
        await close_db()
        logger.info("Trace worker shut down cleanly.")


if __name__ == "__main__":
    asyncio.run(main())
