import asyncio
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("tomato.eval_worker")


async def main() -> None:
    logger.info("Eval & shadow worker scaffold started (implemented in Tasks 9 & 11).")
    while True:
        await asyncio.sleep(60)


if __name__ == "__main__":
    asyncio.run(main())
