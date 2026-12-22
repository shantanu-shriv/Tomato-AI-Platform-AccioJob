import asyncio
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("tomato.trace_worker")


async def main() -> None:
    logger.info("Trace worker scaffold started (full consumer implemented in Task 8).")
    while True:
        await asyncio.sleep(60)


if __name__ == "__main__":
    asyncio.run(main())
