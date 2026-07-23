"""This the config.py file that contains the harcoded values for the easier and effective acccess"""


import logging


"""Setting up the logger for the Effective communication"""


def setup_logging():

    logging.basicConfig(

        level=logging.INFO,
        format=" %(asctime)s || %(name)s || %(levelname)s || %(message)s "
    )


setup_logging()


logger=logging.getLogger(__name__)


"""Class config for getting the harcoded vars variable"""


class Config:

    """creating the classmethod for the validating the vars"""
    
    # Mongo Configuration
    MONGO_DB_NAME="advanced_chatbot"
    MONGO_COLLECTION_NAME="session_collection"


    # Gemini Model

    GEMINI_MODEL="gemini-2.5-flash-lite"

    # file upload limit (for mainly the PDF and docx files )


    MAX_FILE_LIMIT=10 * 1024 *1024  # 25 Mb


    @classmethod
    def validate(cls):

        logger.info(f"""
                    
            "MONGO_DB_NAME" : {cls.MONGO_DB_NAME}
            "MONGO_COLLECTION_NAME" : {cls.MONGO_COLLECTION_NAME}
            "MAX_FILE_SIZE_UPLOAD": {cls.MAX_FILE_LIMIT}

        """)

        logger.info("The hardcoded vars are loaded for the smooth operation of the application")



# creating the singleton instance for the security purpose

config=Config()
