import requests
import os
from langchain.tools import tool
from bs4 import BeautifulSoup
from tavily import TavilyClient
from dotenv import load_dotenv
from rich import print
load_dotenv()

tavily_client = TavilyClient(api_key = os.getenv("TAVILY_API_KEY"))

@tool("tavily_topic_search")
def tavily_topic_search(query: str) -> str:
    """Search Tavily for a natural-language topic query and return titles, URLs, and snippets."""
    results = tavily_client.search(query = query, max_results = 5)

    out = []

    for r in results['results']:
            out.append(
                f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}\n"
            )
        
    return "\n----\n".join(out)
    


@tool
def scrape_url(url: str) -> str:
    """Scrape and return clean text content from a given URL."""

    try:
        resp = requests.get(
            url,
            timeout=10,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")

        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        return soup.get_text(separator=" ", strip=True)[:3000]

    except requests.exceptions.HTTPError as e:
        return f"Website returned an HTTP error: {e}"

    except requests.exceptions.RequestException as e:
        return f"Could not access URL: {str(e)}"


# print(scrape_url.invoke("https://sports.ndtv.com/cricket/players/967-virat-kohli-playerprofile/news.html"))