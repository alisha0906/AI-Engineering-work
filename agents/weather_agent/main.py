from openai import OpenAI
from dotenv import load_dotenv
import requests
import re
"gemini-2.5-flash",
load_dotenv()

#In this first we have designed the main function, but if for weather we ask the LLM, that what is the current weather in Delhi,
# then the LLM can not answer it, as LLM has pre-trained data, so we created the function get_weather which has the API that returns the weather
# Now, we can use the chain of prompting style that we don't create the function, and LLM itself automatically calls the api and return the correct result as user demands.
client = OpenAI(
    api_key=os.environ["GOOGLE_API_KEY"],
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)
# -----------------------
# System prompt
# -----------------------
SYSTEM_PROMPT = """
You are a smart assistant that can answer user questions and also fetch live weather data using a function called `get_weather(city)`.

Rules:
1. If the user asks about weather OR provides just a city name (like "Delhi"), call the function.
2. Always call the function in EXACTLY this format:
   CALL_FUNCTION: get_weather("<city>")
   - Use double quotes.
   - No extra text.
3. Wait for the system to return the function output:
   RESULT: <data>
4. Use the RESULT to produce a natural, human-friendly answer.
5. Never guess or hallucinate weather.
6. If unsure of the city, ask the user for clarification.
7. Do NOT reveal function calls or internal reasoning in the final answer.
"""

# -----------------------
# Weather function
# -----------------------
def get_weather(city: str):
    url = f"https://wttr.in/{city}?format=%C+%t"
    headers = {"User-Agent": "Mozilla/5.0"}  # Required by wttr.in

    try:
        response = requests.get(url, headers=headers, timeout=5)
        if response.status_code == 200 and response.text.strip():
            return f"The weather in {city} is {response.text.strip()}"
        else:
            return f"Weather fetch failed for {city}"
    except Exception as e:
        return f"Error fetching weather for {city}: {str(e)}"
# -----------------------
# Extract city from user input (case-insensitive)
# -----------------------
def extract_city(user_query: str):
    cities = re.findall(r'\b[A-Za-z]+\b', user_query)
    non_cities = {"weather", "in", "current", "temperature", "what", "is", "the"}
    for word in cities:
        if word.lower() not in non_cities:
            return word
    return None

# -----------------------
# Format weather output nicely
# -----------------------
def format_weather(result: str):
    try:
        parts = result.split("is ")
        if len(parts) < 2:
            return result
        city = parts[0].split(" in ")[1]
        condition_temp = parts[1].strip()
        if " " in condition_temp:
            condition, temp = condition_temp.split(" ", 1)
            return f"The weather in {city} is {condition.lower()} with a temperature of {temp}"
        return result
    except Exception:
        return result

# -----------------------
# Main agent loop
# -----------------------
def main():
    while True:
        user_query = input("> ").strip()
        if user_query.lower() in ["quit", "exit"]:
            break

        # Step 1: Ask LLM what to do
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_query}
        ]

        response = client.chat.completions.create(
            model="gemini-2.5-flash",
            messages=messages
        )

        reply = response.choices[0].message.content

        # Step 2: Check if LLM wants to call get_weather
        match = re.search(r'get_weather\("(.+?)"\)', reply)

        if match:
            city = match.group(1)
            result = get_weather(city)
            final_result = format_weather(result)
            print(final_result)

        else:
            # Step 3: Fallback - if query contains "weather", try to extract city
            if "weather" in user_query.lower():
                city = extract_city(user_query)
                if city:
                    result = get_weather(city)
                    final_result = format_weather(result)
                    print(final_result)
                    continue
            # Step 4: Normal LLM answer
            print(reply)

if __name__ == "__main__":
    main()