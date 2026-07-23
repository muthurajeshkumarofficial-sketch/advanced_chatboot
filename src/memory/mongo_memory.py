"""
mongo_memory.py

Sets up MongoDB-based memory for the chatbot:
- MongoDBSaver: Short-term memory (checkpointer) for session-scoped conversation state
- MongoDBStore: Long-term memory for user-scoped facts and preferences across sessions
"""

import logging
from typing import Optional
from pymongo import MongoClient
from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph.store.mongodb import MongoDBStore
from src.config.config import setup_logging, config
from src.config.env_config import env_config

# Logger
setup_logging()
logger = logging.getLogger(__name__)


class MongoMemoryManager:
    """
    Manages MongoDB connections for short-term and long-term memory.
    
    Short-term memory (checkpointer): Persists conversation state per session.
    Long-term memory (store): Persists user facts/preferences across sessions.
    """
    
    def __init__(self):
        """Initialize MongoDB client and memory components."""
        self.client: Optional[MongoClient] = None
        self.checkpointer: Optional[MongoDBSaver] = None
        self.store: Optional[MongoDBStore] = None
        logger.info("MongoMemoryManager initialized")
    
    def connect(self) -> None:
        """
        Establish connection to MongoDB and initialize checkpointer and store.
        
        Raises:
            Exception: If MongoDB connection fails.
        """
        try:
            logger.info(f"Connecting to MongoDB at {env_config.MONGO_URI}")
            self.client = MongoClient(env_config.MONGO_URI)
            
            # Test connection
            self.client.admin.command('ping')
            logger.info("MongoDB connection successful")
            
            # Initialize short-term memory (checkpointer)
            # Uses session_id as thread_id to persist conversation state per session
            self.checkpointer = MongoDBSaver(
                client=self.client,
                db_name=config.MONGO_DB_NAME
            )
            logger.info(f"MongoDBSaver (checkpointer) initialized with db={config.MONGO_DB_NAME}")
            
            # Initialize long-term memory (store)
            # Uses namespaces: ("users", user_id) or ("sessions", session_id)
            # Get the actual collection object from the database
            db = self.client[config.MONGO_DB_NAME]
            collection = db[config.MONGO_COLLECTION_NAME]
            
            self.store = MongoDBStore(
                client=self.client,
                db_name=config.MONGO_DB_NAME,
                collection=collection
            )
            logger.info(f"MongoDBStore (long-term store) initialized with db={config.MONGO_DB_NAME}, collection={config.MONGO_COLLECTION_NAME}")
            
        except Exception as e:
            logger.error(f"Failed to connect to MongoDB: {e}")
            raise
    
    def disconnect(self) -> None:
        """Close MongoDB connection."""
        if self.client:
            self.client.close()
            logger.info("MongoDB connection closed")
    
    def get_checkpointer(self) -> MongoDBSaver:
        """
        Get the MongoDB checkpointer for short-term memory.
        
        Returns:
            MongoDBSaver instance for conversation state persistence.
        
        Raises:
            RuntimeError: If checkpointer is not initialized.
        """
        if not self.checkpointer:
            raise RuntimeError("Checkpointer not initialized. Call connect() first.")
        return self.checkpointer
    
    def get_store(self) -> MongoDBStore:
        """
        Get the MongoDB store for long-term memory.
        
        Returns:
            MongoDBStore instance for user facts/preferences persistence.
        
        Raises:
            RuntimeError: If store is not initialized.
        """
        if not self.store:
            raise RuntimeError("Store not initialized. Call connect() first.")
        return self.store
    
    def get_namespace(self, user_id: Optional[str], session_id: str) -> tuple[str, str]:
        """
        Determine the namespace for long-term store based on user_id availability.
        
        Args:
            user_id: Optional user identifier from auth/session.
            session_id: Session identifier.
        
        Returns:
            Tuple of (namespace_type, namespace_id) for store operations.
            If user_id is provided: ("users", user_id)
            Otherwise: ("sessions", session_id) as temporary fallback.
        """
        if user_id:
            namespace = ("users", user_id)
            logger.info(f"Using user-scoped namespace: {namespace}")
        else:
            namespace = ("sessions", session_id)
            logger.info(f"Using session-scoped namespace (no user_id): {namespace}")
        
        return namespace


# Singleton instance
mongo_memory = MongoMemoryManager()


def initialize_memory() -> MongoMemoryManager:
    """
    Initialize and connect MongoDB memory manager.
    
    Returns:
        Connected MongoMemoryManager instance.
    
    Raises:
        Exception: If connection fails.
    """
    mongo_memory.connect()
    return mongo_memory


logger.info("MongoMemoryManager module loaded")
