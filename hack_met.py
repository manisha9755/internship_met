import os
from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI
model = "gemini-3.5-flash-lite"
api_key = os.getenv("API_KEY")
temperature = 0.1

llm= ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=temperature,
        max_retries=2,  # helps with occasional free-tier rate limits
    )

response = llm.invoke("""As a South Indian festival business analyst, provide the cultural and business
harvesting sentiment for the upcoming Sankranthi festival (2027) across South
Indian states (Andhra Pradesh, Telangana, Tamilnadu, Kerala, Karnataka).

Think step by step. Complete each sub task in order and show your reasoning
for each step before moving to the next.

Sub task: Identify all the business regions across the South Indian states
          (for example: major cities, towns, rural/agri belts, markets)
Sub task: Identify websites that provide business sentiment for each of the
          identified regions
Sub task: Get the business sentiment (cultural + harvest related) from each
          of the identified websites
Sub task: Consolidate all the above results into one summary per state
Sub task: Formulate the final response in JSON format""")

print("Type of response :", type(response).__name__)  # AIMessage
print("Answer           :", response.content)
print("Token usage      :", response.usage_metadata)