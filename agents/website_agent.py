import asyncio
import sys
import hashlib
import re

from crawl4ai import AsyncWebCrawler
from crawl4ai.async_configs import BrowserConfig, CrawlerRunConfig
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.utils import store_documents


# =========================
# WINDOWS EVENT LOOP
# =========================
if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(
        asyncio.WindowsProactorEventLoopPolicy()
    )


class WebsiteAgent:

    async def _crawl(self, url: str) -> str:

        browser_cfg = BrowserConfig()

        run_cfg = CrawlerRunConfig(
            exclude_all_images=True,
            remove_overlay_elements=True
        )

        async with AsyncWebCrawler(
            config=browser_cfg
        ) as crawler:

            result = await crawler.arun(
                url=url,
                config=run_cfg
            )

            if not result.success:
                raise RuntimeError(
                    "Website crawl failed"
                )

            text = result.markdown or result.raw_html or ""

            # CLEAN WEBSITE NOISE
            text = re.sub(r"\n{2,}", "\n", text)
            text = re.sub(r"[^\x00-\x7F]+", " ", text)

            print("\n===== CRAWLED WEBSITE TEXT =====\n")
            print(text[:1000])
            print("\n===============================\n")

            return text


    def _collection_name(self, url: str) -> str:

        h = hashlib.md5(
            url.encode("utf-8")
        ).hexdigest()[:12]

        return f"website_{h}"


    def ingest(self, url: str) -> str:

        try:
            loop = asyncio.get_running_loop()

        except RuntimeError:
            loop = None


        if loop and loop.is_running():

            text = asyncio.run_coroutine_threadsafe(
                self._crawl(url),
                loop
            ).result()

        else:

            text = asyncio.run(
                self._crawl(url)
            )


        # UPDATED CHUNK SIZE
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )

        chunks = splitter.split_text(text)

        collection_name = self._collection_name(url)

        store_documents(
            chunks,
            collection_name
        )

        return collection_name