"""Sankranthi 2027 sentiment for South India - simple LangChain + Gemini chain."""
import json
import os
import sys
import time

from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI

STATES = "Andhra Pradesh, Telangana, Tamil Nadu, Kerala, Karnataka"
USE_SEARCH = os.getenv("USE_SEARCH", "false").lower() == "true"
SOURCE_RULE = ("Use only facts from search results. " if USE_SEARCH else
               "You have no live web access: state clearly that findings are general "
               "estimates, give no invented numbers or URLs, and say 'no data' if unsure. ")
RULES = ("Think step by step and show your reasoning before the result. " + SOURCE_RULE +
         "Note: the 2026 monsoon was deficient in South India (El Nino).")


def make_step(instruction):
    """One chain-of-thought step = prompt template text."""
    return ChatPromptTemplate.from_template(f"{RULES}\n\n{instruction}")


def build_chain(llm, search_llm):
    regions = make_step(
        f"Sub task 1: Identify business regions (cities, towns, agri belts) for the "
        f"Sankranthi 2027 festival in: {STATES}.") | search_llm | StrOutputParser()

    websites = make_step(
        "Sub task 2: For these regions, list websites that report business or "
        "harvest sentiment:\n{regions}") | search_llm | StrOutputParser()

    sentiment = make_step(
        "Sub task 3: Using these websites, get the cultural, business and harvest "
        "sentiment for each state (Positive/Neutral/Negative/Mixed/No data):\n{websites}"
    ) | search_llm | StrOutputParser()

    summary = make_step(
        "Sub task 4: Consolidate into one summary per state:\n{sentiment}"
    ) | llm | StrOutputParser()

    final_json = ChatPromptTemplate.from_template(
        "Convert this into valid JSON only, no other text. Format: "
        '{{"festival": "Sankranthi 2027", "states": [{{"state": "", "regions": [], '
        '"websites": [], "harvest": "", "business": "", "cultural": "", '
        '"overall": "", "reason": ""}}]}}\n\n{summary}'
    ) | llm | JsonOutputParser()

    # Each assign() adds a key that the next step can use.
    return (RunnablePassthrough.assign(regions=regions)
            | RunnablePassthrough.assign(websites=websites)
            | RunnablePassthrough.assign(sentiment=sentiment)
            | RunnablePassthrough.assign(summary=summary)
            | RunnablePassthrough.assign(result=final_json))


def main():
    load_dotenv()
    if not os.getenv("GOOGLE_API_KEY"):          # key lives in .env, not in code
        sys.exit("Set GOOGLE_API_KEY in your .env file.")

    llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                                 google_api_key=os.getenv("GOOGLE_API_KEY"),
                                 temperature=0.2, max_retries=1)
    # Search grounding needs a paid plan on Gemini 3+ models; off by default.
    search_llm = llm.bind_tools([{"google_search": {}}]) if USE_SEARCH else llm

    for attempt in range(1, 4):                  # simple retry
        try:
            output = build_chain(llm, search_llm).invoke({})
            with open("sankranthi_result.json", "w", encoding="utf-8") as f:
                json.dump(output["result"], f, indent=2)
            print(json.dumps(output["result"], indent=2))
            return
        except Exception as err:
            print(f"Attempt {attempt} failed: {type(err).__name__}: {err}")
            if "429" in str(err) or "RESOURCE_EXHAUSTED" in str(err):
                time.sleep(60)   # wait for the per-minute quota to reset
    sys.exit("All attempts failed.")


if __name__ == "__main__":
    main()
