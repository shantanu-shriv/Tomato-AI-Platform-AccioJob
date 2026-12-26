import asyncio
import logging
import signal

from tomato_shared import close_db, close_redis, init_db
from tomato_shared.embeddings import warm_embedding_model

from tomato_eval_worker.runner import EvalRunner, close_eval_http_client
from tomato_eval_worker.shadow import ShadowConsumer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("tomato.eval_worker")


async def main() -> None:
    await init_db()
    await asyncio.to_thread(warm_embedding_model)
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    eval_runner = EvalRunner()
    shadow_consumer = ShadowConsumer()
    try:
        await asyncio.gather(
            eval_runner.run_forever(stop_event=stop_event),
            shadow_consumer.run_forever(stop_event=stop_event),
        )
    finally:
        await close_eval_http_client()
        await close_redis()
        await close_db()
        logger.info("Eval & shadow worker shut down cleanly.")


if __name__ == "__main__":
    asyncio.run(main())
