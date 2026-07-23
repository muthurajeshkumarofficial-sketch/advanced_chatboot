"""
env_config.py

    This is the file that connects the ENV vars and safely import them in to the system 



"""

import os
import logging
from src.config.config import setup_logging
from dotenv import load_dotenv

"""Setup the logging for the debugging process"""
setup_logging()
logger=logging.getLogger(__name__)

# ENV vars using the load_dotenv()

load_dotenv()


# Class Env_config for gathering the ENV vars 
class Env_config:

    logger.info("Received the request for getting the env vars")

    GEMINI_API_KEY=os.getenv("GEMINI_API_KEY","")

    MONGO_URI=os.getenv("MONGO_URI","localhost:270101")

    TAVILY_API_KEY=os.getenv("TAVILY_API_KEY","")

    OPENWEATHER_API_KEY=os.getenv("OPENWEATHER_API_KEY")

    @staticmethod   
    def _mask_key(key : str) -> str:
        masked_key="*"*(len(key) - 3)  + key[-3:]

        return masked_key

    @classmethod
    def validate(cls):

        try:

            logger.info("Validation function for env vars for validating")

            if cls.GEMINI_API_KEY:
                logger.info("Gemini key is configured and ready to use ")
                logger.info(f"Gemini_key_masked  : {cls._mask_key(cls.GEMINI_API_KEY)}")


            else:

                logger.error("Gemini key is not available for usage Application starup failed")
                logger.info("Application starup failed")


            if cls.MONGO_URI:
                logger.info("Mongo URI is available for  the usage and session stroage is active")

            else:
                logger.error("Mongo DB URI is not available ")
                logger.error("Appication startup failed")


            if cls.TAVILY_API_KEY:
                logger.info(f"Travily key is present for the usage {cls._mask_key(cls.TAVILY_API_KEY)}")

            else:
                logger.error("Travily key is not available ")



            if cls.OPENWEATHER_API_KEY:
                logger.info("OPENWEATHER_API_KEY is available")

            else:
                logger.error("OPENWEATHER_API_KEY is not available")


            


        except Exception as e:
            logger.exception(e)
            logger.error("Error occured in the class ENV_CONFIG")

            

# Singleton Instance
env_config=Env_config()

