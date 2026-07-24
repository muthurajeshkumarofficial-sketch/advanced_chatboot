"""
main.py

FastAPI application entry point for the ReAct chatbot.
Exposes /chat endpoint with guardrails, memory, and LangGraph integration.
Includes file upload endpoint for document processing.
"""

import logging
import os
import tempfile
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, status, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware  # Add this import
from pydantic import BaseModel, Field
from typing import Optional
from langchain_core.messages import HumanMessage

from src.config.config import setup_logging, config
from src.config.env_config import env_config
from src.memory.mongo_memory import initialize_memory, mongo_memory
from src.graph.agent_graph import initialize_graph, get_compiled_graph
from src.guardrails.guardrails import (
    validate_input, 
    validate_output, 
    get_fallback_response
)
from src.tools.markdown_converter import convert_markdown_to_text

# Logger
setup_logging()
logger = logging.getLogger(__name__)


# Pydantic models for request/response
class ChatRequest(BaseModel):
    """Request model for /chat endpoint."""
    user_input: str = Field(..., description="User's message/question")
    session_id: str = Field(..., description="Unique session identifier")
    user_id: Optional[str] = Field(None, description="Optional user identifier")
    system_prompt: Optional[str] = Field(None, description="Optional custom system prompt")


class ChatResponse(BaseModel):
    """Response model for /chat endpoint."""
    response: str = Field(..., description="Chatbot's response")
    session_id: str = Field(..., description="Session identifier")
    user_id: Optional[str] = Field(None, description="User identifier if provided")


class FileUploadResponse(BaseModel):
    """Response model for /upload endpoint."""
    message: str = Field(..., description="Status message")
    filename: str = Field(..., description="Uploaded filename")
    file_size: int = Field(..., description="File size in bytes")
    content_length: int = Field(..., description="Extracted content length")
    session_id: str = Field(..., description="Session identifier")


class FileQueryRequest(BaseModel):
    """Request model for /query-file endpoint."""
    query: str = Field(..., description="Question about the uploaded file")
    session_id: str = Field(..., description="Session identifier")
    user_id: Optional[str] = Field(None, description="Optional user identifier")



@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    Handles startup and shutdown events.
    """
    # Startup
    logger.info("=" * 80)
    logger.info("Starting ReAct Chatbot Application")
    logger.info("=" * 80)
    
    try:
        # Validate environment configuration
        logger.info("Validating environment configuration...")
        env_config.validate()
        config.validate()
        
        # Initialize MongoDB memory
        logger.info("Initializing MongoDB memory...")
        initialize_memory()
        logger.info("MongoDB memory initialized successfully")
        
        # Initialize agent graph
        logger.info("Initializing agent graph...")
        initialize_graph()
        logger.info("Agent graph initialized successfully")
        
        logger.info("=" * 80)
        logger.info("Application startup complete - ready to accept requests")
        logger.info("=" * 80)
        
    except Exception as e:
        logger.error(f"Application startup failed: {e}", exc_info=True)
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down application...")
    try:
        mongo_memory.disconnect()
        logger.info("MongoDB connection closed")
    except Exception as e:
        logger.error(f"Error during shutdown: {e}")
    
    logger.info("Application shutdown complete")



# Initialize FastAPI app with lifespan
app = FastAPI(
    title="ReAct Chatbot API",
    description="General-purpose chatbot with tool integration and memory",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def render_ui():
    """Render the frontend UI from ui.html."""
    ui_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ui.html")
    return FileResponse(ui_path, media_type="text/html")

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint.
    
    Flow:
    1. Apply input guardrails
    2. Invoke LangGraph agent with session context
    3. Apply output guardrails
    4. Return response
    """
    logger.info(f"Received chat request: session_id={request.session_id}, "
                f"user_id={request.user_id}, input_length={len(request.user_input)}")
    
    try:
        # Step 1: Input guardrail
        input_validation = validate_input(request.user_input)
        
        if not input_validation["valid"]:
            logger.warning(f"Input guardrail failed: {input_validation['reason']}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=input_validation["reason"]
            )
        
        sanitized_input = input_validation["sanitized_input"]
        logger.info("Input guardrail passed")
        
        # Step 2: Invoke agent graph
        graph = get_compiled_graph()
        
        # Prepare initial state
        initial_state = {
            "messages": [HumanMessage(content=sanitized_input)],
            "session_id": request.session_id,
            "user_id": request.user_id,
            "system_prompt": request.system_prompt
        }
        
        # Configure with thread_id for checkpointer
        graph_config = {
            "configurable": {
                "thread_id": request.session_id
            }
        }
        
        logger.info(f"Invoking agent graph for session {request.session_id}")
        
        # Invoke graph and get final state
        final_state = graph.invoke(initial_state, config=graph_config)
        
        # Extract the last AI message as response
        if not final_state["messages"]:
            logger.error("Agent returned empty messages list")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Agent failed to generate response"
            )
        
        last_message = final_state["messages"][-1]
        agent_response = last_message.content if hasattr(last_message, 'content') else str(last_message)
        
        logger.info(f"Agent response generated, length={len(agent_response)}")
        
        # Step 3: Output guardrail
        output_validation = validate_output(agent_response, sanitized_input)
        
        if not output_validation["valid"]:
            logger.error(f"Output guardrail failed: {output_validation['reason']}")
            final_response = output_validation.get("fallback", get_fallback_response("output"))
        else:
            final_response = output_validation["sanitized_output"]
            if output_validation.get("truncated"):
                logger.warning("Response was truncated due to length")
        
        logger.info("Output guardrail passed")
        
        # Step 4: Return response
        return ChatResponse(
            response=final_response,
            session_id=request.session_id,
            user_id=request.user_id
        )
    
    except HTTPException:
        raise
    
    except Exception as e:
        logger.error(f"Error processing chat request: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing request: {str(e)}"
        )



@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler for unhandled errors."""
    logger.error(f"Unhandled exception in {request.url}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal server error",
            "message": "An unexpected error occurred. Please try again later."
        }
    )


@app.get("/health")
async def health():
    """Health check endpoint."""
    try:
        mongo_memory.client.admin.command('ping')
        return {"status": "healthy", "mongodb": "connected"}
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unhealthy", "mongodb": "disconnected", "error": str(e)}
        )


# In-memory storage for uploaded file content (per session)
uploaded_files_cache = {}


@app.post("/upload", response_model=FileUploadResponse)
async def upload_file(
    file: UploadFile = File(...),
    session_id: str = Form(...)
):
    """
    Upload a file and convert it to markdown text.
    
    Supported formats: PDF, DOCX, XLSX, PPTX, images, and more.
    Maximum file size is configured in config.MAX_FILE_LIMIT.
    """
    logger.info(f"File upload: filename={file.filename}, session={session_id}")
    
    try:
        # Read file content
        file_content = await file.read()
        file_size = len(file_content)
        
        # Validate file size
        if file_size > config.MAX_FILE_LIMIT:
            logger.warning(f"File too large: {file_size} bytes")
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File size exceeds {config.MAX_FILE_LIMIT // (1024*1024)} MB limit"
            )
        
        if file_size == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty"
            )
        
        logger.info(f"File size: {file_size} bytes (valid)")
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as temp_file:
            temp_file.write(file_content)
            temp_file_path = temp_file.name
        
        try:
            # Convert to markdown
            markdown_content = convert_markdown_to_text(temp_file_path)
            
            if isinstance(markdown_content, dict) or "Error" in str(markdown_content):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Failed to process file: {markdown_content}"
                )
            
            content_length = len(markdown_content)
            logger.info(f"Converted to markdown: {content_length} chars")
            
            # Cache file content
            uploaded_files_cache[session_id] = {
                "filename": file.filename,
                "content": markdown_content,
                "file_size": file_size,
                "content_length": content_length
            }
            
            return FileUploadResponse(
                message="File uploaded and processed successfully",
                filename=file.filename,
                file_size=file_size,
                content_length=content_length,
                session_id=session_id
            )
        
        finally:
            try:
                os.unlink(temp_file_path)
            except Exception as e:
                logger.warning(f"Failed to delete temp file: {e}")
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing upload: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing file: {str(e)}"
        )


@app.post("/query-file", response_model=ChatResponse)
async def query_file(request: FileQueryRequest):
    """
    Query about a previously uploaded file.
    
    The file content is provided as context to the LLM.
    """
    logger.info(f"File query: session={request.session_id}")
    
    try:
        # Check if file exists
        if request.session_id not in uploaded_files_cache:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No file uploaded for this session. Upload a file first."
            )
        
        file_data = uploaded_files_cache[request.session_id]
        
        # Validate query input
        input_validation = validate_input(request.query)
        if not input_validation["valid"]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=input_validation["reason"]
            )
        
        sanitized_query = input_validation["sanitized_input"]
        
        # Create enhanced prompt with file content
        enhanced_prompt = f"""I have uploaded a file named '{file_data['filename']}' with the following content:

---FILE CONTENT START---
{file_data['content'][:50000]}
---FILE CONTENT END---

Based on this file content, please answer the following question:
{sanitized_query}"""
        
        # Invoke agent
        graph = get_compiled_graph()
        initial_state = {
            "messages": [HumanMessage(content=enhanced_prompt)],
            "session_id": request.session_id,
            "user_id": request.user_id,
            "system_prompt": None
        }
        
        graph_config = {"configurable": {"thread_id": request.session_id}}
        final_state = graph.invoke(initial_state, config=graph_config)
        
        if not final_state["messages"]:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Agent failed to generate response"
            )
        
        last_message = final_state["messages"][-1]
        agent_response = last_message.content if hasattr(last_message, 'content') else str(last_message)
        
        # Output validation
        output_validation = validate_output(agent_response, sanitized_query)
        final_response = output_validation.get("sanitized_output") if output_validation["valid"] else output_validation.get("fallback", get_fallback_response("output"))
        
        return ChatResponse(
            response=final_response,
            session_id=request.session_id,
            user_id=request.user_id
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in file query: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing query: {str(e)}"
        )


@app.delete("/file/{session_id}")
async def delete_file(session_id: str):
    """Delete uploaded file from cache."""
    if session_id in uploaded_files_cache:
        filename = uploaded_files_cache[session_id]["filename"]
        del uploaded_files_cache[session_id]
        logger.info(f"File '{filename}' deleted for session {session_id}")
        return {"message": f"File '{filename}' deleted successfully"}
    else:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No file found for this session"
        )


logger.info("FastAPI application module loaded")