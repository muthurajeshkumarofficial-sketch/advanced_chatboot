"""
Weather Tool - OpenWeatherMap integration

Mandatory arguments: country_code, state
Resolves state+country -> lat/lon via Geocoding API,
then fetches current conditions via the Current Weather API.
"""


import logging
import requests
from langchain.tools import tool
from src.config.env_config import env_config
from src.config.config import setup_logging


# Logger
setup_logging()
logger = logging.getLogger(__name__)

# validation
env_config.validate()

# Weather API Key
weather_key = env_config.OPENWEATHER_API_KEY

# URL for getting the latitude and longitude of state and country
GEOCODING_API_URL = "http://api.openweathermap.org/geo/1.0/direct"

# Getting the climate data with lat and lon
WEATHER_STATION_API_URL = "https://api.openweathermap.org/data/2.5/weather"


@tool
def weather_tool(country_code: str, state: str) -> str:
    """
    Fetch current weather conditions for a given state/region and country.

    Args:
        country_code: ISO 3166 country code (e.g., 'IN', 'US').
        state: State, region, or city name (e.g., 'Tamil Nadu', 'Chennai').

    Returns:
        A formatted string summarizing current weather conditions,
        or an error message if the location can't be resolved.
    """
    logger.info("Weather tool is called for the execution")

    try:
        response = requests.get(
            GEOCODING_API_URL,
            params={
                "q": f"{state},{country_code}",
                "limit": 1,
                "appid": weather_key,
            },
            timeout=10,
        )
        logger.info("Getting the latitude and longitude")
        response.raise_for_status()
        meta_details = response.json()

        if not meta_details:
            logger.warning(f"No geocoding match for state='{state}', country='{country_code}'")
            return f"Could not find location for '{state}, {country_code}'."

        lat, lon = meta_details[0]["lat"], meta_details[0]["lon"]
        resolved_name = meta_details[0].get("name", state)
        resolved_state = meta_details[0].get("state", "N/A")  # not present outside the US
        logger.info("Gathered the latitude and longitude values from the API URL")

        # Getting the current forecast
        weather_response = requests.get(
            WEATHER_STATION_API_URL,
            params={
                "lat": lat,
                "lon": lon,
                "appid": weather_key,
                "units": "metric",
            },
            timeout=10,
        )
        weather_response.raise_for_status()
        resp = weather_response.json()
        logger.info("Generated the response for the required fields")

        main = resp.get("main", {})
        weather_desc = resp.get("weather", [{}])[0].get("description", "unknown")

        return (
            f"Weather Forecast Details\n\n"
            f"Location    : {resolved_name}\n"
            f"State       : {resolved_state}\n"
            f"Country     : {meta_details[0].get('country', country_code)}\n"
            f"Latitude    : {lat}\n"
            f"Longitude   : {lon}\n"
            f"Condition   : {weather_desc}\n"
            f"Temperature : {main.get('temp')}°C\n"
            f"Feels Like  : {main.get('feels_like')}°C\n"
            f"Humidity    : {main.get('humidity')}%\n"
        )

    except requests.exceptions.RequestException as e:
        logger.error(f"OpenWeather API error: {e}")
        return f"Error fetching weather data: {e}"
    except (KeyError, IndexError) as e:
        logger.error(f"Unexpected response structure: {e}")
        return "Error parsing weather data."



if __name__ == "__main__":
    resp = weather_tool.invoke({"country_code": "IN", "state": "Chennai"})
    print(resp)