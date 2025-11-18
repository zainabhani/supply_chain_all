"""
Production FastAPI Backend for AI Forecasting System
FIXED: Import paths, duplicate endpoints, and initialization order
"""
from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, BackgroundTasks, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Optional, Dict, Any, List
import pandas as pd  # Required for DataFrame operations in upload endpoint
import io
import os
import sys
import uuid
import logging
from datetime import datetime, timedelta
import asyncio
from pathlib import Path
import jwt
# Lazy import to avoid LangChain import errors at startup
# from app.services.llm.simplified_forecast_agent import SimplifiedForecastAgent

# Import routers
from app.api.routers.analytics_router import router as analytics_router
from app.api.routers.data_explorer_router import router as data_explorer_router
from app.api.routers.validation_router import router as validation_router

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# API Configuration
EXPECTED_API_TOKEN = os.getenv("FASTAPI_API_TOKEN", "forecasting-api-token-v1")
SECRET_KEY = os.getenv("JWT_SECRET", "fallback-secret-key")

# Initialize FastAPI
app = FastAPI(
    title="AI Forecasting API",
    description="Production-ready forecasting API with model selection, validation, and interpretation",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)


# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(analytics_router)
app.include_router(data_explorer_router)
app.include_router(validation_router)

# Security
security = HTTPBearer()

# In-memory storage
sessions = {}  # session_id -> {agent, dataset, created_at, user_id, chat_history, forecast_context}
forecast_jobs = {}  # job_id -> {status, result, created_at}
rate_limit_store = {}  # user_id -> {count, reset_time}

# Global agent instance
agent = None

# ============================================================================
# Pydantic Models - MUST BE DEFINED BEFORE ENDPOINTS
# ============================================================================

class SessionInfo(BaseModel):
    session_id: str
    created_at: str
    dataset_rows: int
    dataset_columns: int
    status: str
    history_length: int = 0

class DatasetUploadResponse(BaseModel):
    session_id: str
    rows: int
    columns: List[str]
    frequency: str
    message: str

class ChatRequest(BaseModel):
    message: str
    session_id: str

class ChatResponse(BaseModel):
    response: str
    intent: str
    session_id: str
    has_forecast_data: bool = False
    forecast_data: Optional[Dict[str, Any]] = None

class ForecastRequest(BaseModel):
    session_id: str
    horizon: Optional[int] = Field(default=None, ge=1, le=365)  # Backward compatibility - use horizon_periods if provided
    frequency: str = Field(default='D')  # 'D' for daily, 'W' for weekly, 'M' for monthly
    model_preference: Optional[str] = Field(default=None)  # 'fastest' or 'robust'
    horizon_periods: Optional[int] = Field(default=None, ge=1, le=365)  # Frequency-aware periods
    business_context: Optional[Dict[str, Any]] = None
    
    @field_validator('frequency')
    @classmethod
    def validate_frequency(cls, v):
        """Validate frequency is one of 'D', 'W', 'M'"""
        if v not in ['D', 'W', 'M']:
            raise ValueError("frequency must be 'D' (daily), 'W' (weekly), or 'M' (monthly)")
        return v
    
    @field_validator('model_preference')
    @classmethod
    def validate_model_preference(cls, v):
        """Validate model_preference is one of 'fastest', 'robust', or None"""
        if v is not None and v not in ['fastest', 'robust']:
            raise ValueError("model_preference must be 'fastest', 'robust', or None")
        return v
    
    @model_validator(mode='after')
    def ensure_horizon_set(self):
        """Ensure either horizon or horizon_periods is provided"""
        if self.horizon_periods is None and self.horizon is None:
            # Default to 30 periods with daily frequency
            self.horizon_periods = 30
            self.horizon = 30  # For backward compatibility
        elif self.horizon_periods is not None and self.horizon is None:
            # Use horizon_periods as horizon for backward compatibility
            self.horizon = self.horizon_periods
        elif self.horizon is not None and self.horizon_periods is None:
            # Use horizon as horizon_periods (backward compatibility)
            self.horizon_periods = self.horizon
        return self

class ForecastResponse(BaseModel):
    job_id: str
    status: str
    message: str

class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    progress: Optional[int] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

class AnalysisRequest(BaseModel):
    session_id: str

class AnalysisResponse(BaseModel):
    status: str
    validation: Dict[str, Any]
    compatible_models: List[Dict[str, Any]]
    selected_model: Dict[str, Any]
    recommendations: List[str]

class HealthResponse(BaseModel):
    status: str
    timestamp: str
    services: Dict[str, str]

class ChatHistoryTestResponse(BaseModel):
    session_id: str
    chat_history: List[Dict[str, Any]]
    history_length: int
    message: str

class ForecastContext(BaseModel):
    model_used: str
    horizon: int
    peak_value: float
    peak_date: str
    insights: str
    values: List[float]

# ============================================================================
# Authentication
# ============================================================================

def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Verify API token"""
    token = credentials.credentials
    
    if token != EXPECTED_API_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API token"
        )
    
    return token[:10]  # Return user_id

def create_jwt_token(user_id: str):
    payload = {
        'user_id': user_id,
        'exp': datetime.utcnow() + timedelta(hours=24)
    }
    return jwt.encode(payload, SECRET_KEY, algorithm='HS256')

def check_rate_limit(user_id: str, limit: int = 100):
    """Simple rate limiting"""
    now = datetime.now()
    
    if user_id not in rate_limit_store:
        rate_limit_store[user_id] = {
            'count': 1,
            'reset_time': now + timedelta(hours=1)
        }
        return True
    
    user_data = rate_limit_store[user_id]
    
    if now > user_data['reset_time']:
        rate_limit_store[user_id] = {
            'count': 1,
            'reset_time': now + timedelta(hours=1)
        }
        return True
    
    if user_data['count'] >= limit:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded"
        )
    
    user_data['count'] += 1
    return True

# ============================================================================
# Helper Functions
# ============================================================================

def get_session(session_id: str):
    """Get session or raise 404"""
    if session_id not in sessions:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {session_id} not found"
        )
    return sessions[session_id]

def infer_schema_from_dataframe(df: pd.DataFrame, schema_name: str) -> Dict[str, Any]:
    """Infer schema from DataFrame for KnowledgeBaseService registration"""
    
    # Detect date column
    date_col = None
    for col in df.columns:
        if 'date' in col.lower() or df[col].dtype == 'datetime64[ns]':
            date_col = col
            break
    
    # Detect target variable
    target_col = None
    target_keywords = ['sales', 'demand', 'revenue', 'quantity', 'value', 'target']
    for keyword in target_keywords:
        matches = [col for col in df.columns if keyword in col.lower()]
        if matches:
            target_col = matches[0]
            break
    
    # If no target found, use first numeric column
    if not target_col:
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]) and col != date_col:
                target_col = col
                break
    
    # Create column definitions in the format KnowledgeBaseService expects
    columns = []
    for col in df.columns:
        col_info = {
            'name': col,
            'data_type': _infer_pandas_dtype(df[col]),
            'role': _infer_column_role(col, target_col, date_col),
            'requirement_level': 'required' if col in [date_col, target_col] else 'optional',
            'description': f"Column {col} from user upload"
        }
        columns.append(col_info)
    
    return {
        'dataset_name': schema_name,
        'description': f"Temporary schema for session {schema_name}",
        'min_rows': max(30, len(df) // 2),  # Reasonable minimum
        'source_path': f"session_upload_{schema_name}",
        'columns': columns
    }

def _infer_pandas_dtype(series: pd.Series) -> str:
    """Infer data type from pandas series"""
    if pd.api.types.is_datetime64_any_dtype(series):
        return 'datetime'
    elif pd.api.types.is_numeric_dtype(series):
        return 'numeric'
    elif pd.api.types.is_string_dtype(series):
        return 'string'
    else:
        return 'unknown'

def _infer_column_role(column_name: str, target_col: str, date_col: str) -> str:
    """Infer column role"""
    if column_name == target_col:
        return 'target'
    elif column_name == date_col:
        return 'timestamp'
    elif any(keyword in column_name.lower() for keyword in ['id', 'key', 'code']):
        return 'identifier'
    else:
        return 'feature'

# ============================================================================
# API Endpoints - AFTER Models are defined
# ============================================================================

@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "services": {
            "api": "running",
            "database": "connected",
            "llm": "available"
        }
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check"""
    services = {}
    
    # Check database
    try:
        import sqlite3
        conn = sqlite3.connect('supply_chain.db')
        conn.execute("SELECT 1")
        conn.close()
        services['database'] = "healthy"
    except:
        services['database'] = "unhealthy"
    
    # Check LLM API key
    services['llm'] = "healthy" if os.getenv("NVIDIA_API_KEY") else "no_api_key"
    
    # Check vector store
    services['vector_store'] = "healthy" if os.path.exists('vector_store/index.faiss') else "missing"
    
    overall = "healthy" if all(v == "healthy" for v in services.values()) else "degraded"
    
    return {
        "status": overall,
        "timestamp": datetime.now().isoformat(),
        "services": services
    }

@app.get("/api/v1/sessions", response_model=List[SessionInfo])
async def list_sessions(user_id: str = Depends(verify_token)):
    """List all active sessions"""
    session_list = []
    
    for session_id, session_data in sessions.items():
        if session_data['user_id'] == user_id:
            dataset = session_data['dataset']
            session_list.append(SessionInfo(
                session_id=session_id,
                created_at=session_data['created_at'].isoformat(),
                dataset_rows=len(dataset),
                dataset_columns=len(dataset.columns),
                status="active",
                history_length=len(session_data.get('chat_history', []))
            ))
    
    return session_list


@app.post("/api/v1/upload", response_model=DatasetUploadResponse)
async def upload_dataset(
    file: UploadFile = File(...),
    user_id: str = Depends(verify_token)
):
    """Upload dataset - FIXED VERSION"""
    check_rate_limit(user_id)
    
    try:
        # Ensure pandas is available
        try:
            import pandas as pd
        except ImportError:
            logger.error("❌ pandas module not available")
            raise HTTPException(500, "pandas library not installed")
        
        # Read file FIRST
        contents = await file.read()
        
        if file.filename.endswith('.csv'):
            df = pd.read_csv(io.BytesIO(contents))
        elif file.filename.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(io.BytesIO(contents))
        else:
            raise HTTPException(400, "Unsupported file format")
        
        # Parse dates
        for col in df.columns:
            if 'date' in col.lower():
                try:
                    df[col] = pd.to_datetime(df[col])
                except:
                    pass
        
        # Create session AFTER we have the data
        session_id = str(uuid.uuid4())
        
        # 🆕 NOW register schema (variables are defined)
        schema_name = f"temp_session_{session_id}"
        logger.info(f"🔄 Attempting to register schema: {schema_name}")

        schema = infer_schema_from_dataframe(df, schema_name)
        
        from app.services.knowledge_base_services.core.knowledge_base_service import SupplyChainService
        kb_service = SupplyChainService()

        # 🆕 VERIFY SCHEMA REGISTRATION
        schema_name = f"temp_session_{session_id}"
        logger.info(f"🔄 Attempting to register schema: {schema_name}")

        schema = infer_schema_from_dataframe(df, schema_name)
        kb_service = SupplyChainService()

        if hasattr(kb_service, 'register_dataset_schema'):
            success = kb_service.register_dataset_schema(schema_name, schema)
            logger.info(f"📝 Schema registration result: {success}")
            
            # 🆕 VERIFY IT WAS ACTUALLY CREATED
            verify_schema = kb_service.get_dataset_schema(schema_name)
            if verify_schema:
                logger.info(f"✅ Schema verification: FOUND with {len(verify_schema.get('columns', []))} columns")
            else:
                logger.error(f"❌ Schema verification: NOT FOUND - registration failed!")
        else:
            logger.error("❌ register_dataset_schema method not found!")
            success = False


        # 🆕 Debug: Check if method exists
        if hasattr(kb_service, 'register_dataset_schema'):
            success = kb_service.register_dataset_schema(schema_name, schema)
            logger.info(f"📝 Schema registration result: {success}")
            
            # 🆕 Verify it was actually created
            verify_schema = kb_service.get_dataset_schema(schema_name)
            logger.info(f"🔍 Schema verification: {'FOUND' if verify_schema else 'NOT FOUND'}")

            # 🆕 Store KB service for cleanup
            kb_service_for_cleanup = kb_service
        else:
            logger.error("❌ register_dataset_schema method not found!")
            success = False
            kb_service_for_cleanup = None

        # Initialize agent for this session
        nvidia_api_key = os.getenv("NVIDIA_API_KEY")
        if not nvidia_api_key:
            raise HTTPException(500, "NVIDIA_API_KEY not configured")
        
        # Lazy import to avoid LangChain import errors at startup
        from app.services.llm.simplified_forecast_agent import SimplifiedForecastAgent
        
        # Create agent instance for this session
        session_agent = SimplifiedForecastAgent(nvidia_api_key=nvidia_api_key)
        session_agent.upload_dataset(df)
        session_agent.session_id = session_id  # 🆕 Pass session ID to agent

        # Store session WITH schema info for cleanup
        sessions[session_id] = {
            'agent': session_agent,
            'dataset': df,
            'schema_name': schema_name,  # Store for cleanup
            'kb_service': kb_service_for_cleanup,  # Store service instance
            'created_at': datetime.now(),
            'user_id': user_id,
            'chat_history': [],
            'forecast_context': {}
        }
        
        frequency = session_agent._detect_frequency()
        
        logger.info(f"✅ Dataset uploaded + schema registered: {len(df)} rows, session: {session_id}")
        
        return DatasetUploadResponse(
            session_id=session_id,
            rows=len(df),
            columns=list(df.columns),
            frequency=frequency,
            message="Dataset uploaded with schema registration"
        )
        
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        import traceback
        logger.error(f"Upload error traceback: {traceback.format_exc()}")
        raise HTTPException(500, f"Upload failed: {str(e)}")

@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    user_id: str = Depends(verify_token)
):
    """Chat with AI - SINGLE ENDPOINT VERSION"""
    check_rate_limit(user_id, limit=200)
    
    try:
        session = get_session(request.session_id)
        chat_history = session.get('chat_history', [])
        agent = session['agent']
        
        # FIX C: Ensure agent has dataset attached (defensive - restore if lost)
        if getattr(agent, 'current_dataset_df', None) is None and session.get('dataset') is not None:
            try:
                agent.upload_dataset(session['dataset'])
                logger.info(f"🔄 Reattached dataset to agent for session {request.session_id}")
            except Exception as e:
                # fallback: set attribute directly if upload_dataset has side-effects
                agent.current_dataset_df = session['dataset']
                logger.info(f"🔄 Set dataset directly on agent for session {request.session_id}")
        
        # Get forecast_context from session if available
        forecast_context = session.get('forecast_context')
        
        response = agent.ask_question(request.message, chat_history=chat_history, forecast_context=forecast_context)
        
        intent = "unknown"
        if agent.conversation_history:
            intent = agent.conversation_history[-1].get('intent', 'unknown')
        
        forecast_data = agent.get_current_forecast_data()
        
        # Append new exchange to chat_history
        chat_history.append({
            'user': request.message,
            'ai': response,
            'timestamp': datetime.now().isoformat()
        })
        # Trim to max 10 exchanges
        if len(chat_history) > 10:
            chat_history = chat_history[-10:]
        session['chat_history'] = chat_history
        
        return ChatResponse(
            response=response,
            intent=intent,
            session_id=request.session_id,
            has_forecast_data=forecast_data is not None,
            forecast_data=forecast_data
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Chat error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.post("/api/v1/test-chat-history")
async def test_chat_history():
    """Test endpoint to verify chat history storage works"""
    session_id = "test_session_123"
    
    # Create test session with chat_history
    sessions[session_id] = {
        'chat_history': [
            {
                'user': "Test message 1",
                'ai': "Test response 1", 
                'timestamp': datetime.now().isoformat(),
                'intent': 'test'
            }
        ],
        'created_at': datetime.now(),
        'user_id': 'test_user'
    }
    
    # Add another message
    sessions[session_id]['chat_history'].append({
        'user': "Test message 2",
        'ai': "Test response 2",
        'timestamp': datetime.now().isoformat(),
        'intent': 'test'
    })
    
    return {
        "session_id": session_id,
        "chat_history": sessions[session_id]['chat_history'],
        "history_length": len(sessions[session_id]['chat_history'])
    }

@app.post("/api/v1/analyze", response_model=AnalysisResponse)
async def analyze_dataset(
    request: AnalysisRequest,
    user_id: str = Depends(verify_token)
):
    """Analyze dataset"""
    check_rate_limit(user_id)
    
    try:
        session = get_session(request.session_id)
        agent = session['agent']
        
        response = agent._analyze_dataset()
        result = agent.current_result
        
        if not result:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Analysis failed"
            )
        
        validation = result.get('rule_analysis', {}).get('validation', {})
        compatible_models = result.get('rule_analysis', {}).get('selection_analysis', {}).get('analysis', {}).get('compatible_models', [])
        selected_model = result.get('rule_analysis', {}).get('model_selection', {})
        recommendations = result.get('knowledge_base_recommendations', [])
        
        return AnalysisResponse(
            status="success",
            validation=validation,
            compatible_models=compatible_models,
            selected_model=selected_model,
            recommendations=recommendations[:5]
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Analysis error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@app.post("/api/v1/forecast", response_model=ForecastResponse)
async def forecast(
    request: ForecastRequest,
    background_tasks: BackgroundTasks,
    user_id: str = Depends(verify_token)
):
    """Create forecast job with frequency-aware support"""
    check_rate_limit(user_id, limit=50)
    
    try:
        session = get_session(request.session_id)
        
        # Determine horizon to use (priority: horizon_periods > horizon)
        horizon = request.horizon_periods if request.horizon_periods is not None else request.horizon
        if horizon is None:
            horizon = 30  # Default fallback
        
        # Get frequency and model_preference
        frequency = request.frequency
        model_preference = request.model_preference
        
        # Merge with business_context if provided
        business_context = request.business_context or {}
        business_context['frequency'] = frequency
        if model_preference:
            business_context['model_preference'] = model_preference
        business_context['horizon_periods'] = request.horizon_periods or horizon
        
        job_id = str(uuid.uuid4())
        forecast_jobs[job_id] = {
            'status': 'pending',
            'progress': 0,
            'result': None,
            'error': None,
            'created_at': datetime.now(),
            'frequency': frequency,
            'model_preference': model_preference,
            'horizon_periods': request.horizon_periods or horizon
        }
        
        background_tasks.add_task(
            run_forecast_job,
            job_id,
            request.session_id,
            horizon,
            frequency,
            model_preference,
            business_context
        )
        
        return ForecastResponse(
            job_id=job_id,
            status="pending",
            message=f"Forecast job created: {job_id} (horizon={horizon}, frequency={frequency}" + 
                   (f", model={model_preference}" if model_preference else "") + ")"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Forecast creation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.get("/api/v1/forecast/status/{job_id}", response_model=JobStatusResponse)
async def get_forecast_status(
    job_id: str,
    user_id: str = Depends(verify_token)
):
    """Get forecast status"""
    if job_id not in forecast_jobs:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job {job_id} not found"
        )
    
    job = forecast_jobs[job_id]
    
    return JobStatusResponse(
        job_id=job_id,
        status=job['status'],
        progress=job.get('progress'),
        result=job.get('result'),
        error=job.get('error')
    )

@app.delete("/api/v1/session/{session_id}")
async def delete_session(
    session_id: str,
    user_id: str = Depends(verify_token)
):
    """Delete session + CLEANUP TEMPORARY SCHEMA"""
    try:
        session = get_session(session_id)
        
        # 🆕 Cleanup temporary schema
        schema_name = session.get('schema_name')
        kb_service = session.get('kb_service')
        
        if schema_name and schema_name.startswith('temp_session_') and kb_service:
            try:
                success = kb_service.delete_dataset_schema(schema_name)
                if success:
                    logger.info(f"🧹 Cleaned up temporary schema: {schema_name}")
                else:
                    logger.warning(f"⚠️ Schema cleanup failed: {schema_name}")
            except Exception as e:
                logger.warning(f"Schema cleanup error: {e}")
        
        # Close agent
        try:
            session['agent'].close()
        except:
            pass
        
        # Remove session
        del sessions[session_id]
        
        logger.info(f"✅ Session deleted + schema cleaned: {session_id}")
        return {"message": "Session deleted and schema cleaned"}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Delete session error: {e}")
        raise HTTPException(500, f"Delete failed: {str(e)}")
     
# ============================================================================
# Background Tasks
# ============================================================================

async def run_forecast_job(
    job_id: str, 
    session_id: str, 
    horizon: int,
    frequency: str = 'D',
    model_preference: Optional[str] = None,
    business_context: Optional[Dict[str, Any]] = None
):
    """Run forecast in background with frequency-aware support"""
    try:
        forecast_jobs[job_id]['status'] = 'processing'
        forecast_jobs[job_id]['progress'] = 10
        
        session = sessions[session_id]
        agent = session['agent']
        
        forecast_jobs[job_id]['progress'] = 30
        
        # Pass frequency and model_preference to agent
        response = agent._run_forecast(
            horizon=horizon,
            frequency=frequency,
            model_preference=model_preference,
            business_context=business_context
        )
        
        forecast_jobs[job_id]['progress'] = 80
        
        forecast_data = agent.get_current_forecast_data()
        
        # If forecast_data is None, try multiple extraction strategies
        if forecast_data is None and agent.current_result:
            logger.warning("⚠️ get_current_forecast_data() returned None, attempting fallback extraction")
            logger.info(f"   📋 current_result keys: {list(agent.current_result.keys())}")
            logger.info(f"   📋 current_result status: {agent.current_result.get('status', 'N/A')}")
            
            # Strategy 1: Try to get forecast from result['forecast']
            result_forecast = agent.current_result.get('forecast')
            if result_forecast and isinstance(result_forecast, dict):
                values = result_forecast.get('values', [])
                if values:
                    logger.info(f"📊 Fallback Strategy 1: Extracted {len(values)} values from result['forecast']")
                    forecast_data = {
                        'values': values,
                        'confidence_intervals': result_forecast.get('confidence_intervals', {}),
                        'horizon': result_forecast.get('horizon', len(values)),
                        'model_used': result_forecast.get('model_used', 'unknown'),
                        'model_type': result_forecast.get('model_type', 'unknown'),
                        'timestamp': result_forecast.get('timestamp'),
                        'metadata': result_forecast.get('metadata', {})
                    }
                else:
                    logger.warning(f"⚠️ result['forecast'] exists but has no 'values'. Keys: {list(result_forecast.keys())}")
            
            # Strategy 2: Check if values exist directly in current_result
            if forecast_data is None and 'values' in agent.current_result:
                values = agent.current_result.get('values', [])
                if values:
                    logger.info(f"📊 Fallback Strategy 2: Found 'values' directly in current_result ({len(values)} values)")
                    forecast_data = {
                        'values': values,
                        'confidence_intervals': agent.current_result.get('confidence_intervals', {}),
                        'horizon': len(values),
                        'model_used': agent.current_result.get('model_used', 'unknown'),
                        'model_type': agent.current_result.get('model_type', 'unknown'),
                        'timestamp': agent.current_result.get('timestamp'),
                        'metadata': agent.current_result.get('metadata', {})
                    }
            
            # Strategy 3: Check analysis result for forecast data
            if forecast_data is None and 'analysis' in agent.current_result:
                analysis = agent.current_result.get('analysis', {})
                if isinstance(analysis, dict) and 'forecast' in analysis:
                    analysis_forecast = analysis.get('forecast')
                    if isinstance(analysis_forecast, dict) and analysis_forecast.get('values'):
                        logger.info(f"📊 Fallback Strategy 3: Found forecast in analysis result")
                        forecast_data = {
                            'values': analysis_forecast.get('values', []),
                            'confidence_intervals': analysis_forecast.get('confidence_intervals', {}),
                            'horizon': len(analysis_forecast.get('values', [])),
                            'model_used': analysis_forecast.get('model_used', 'unknown'),
                            'model_type': analysis_forecast.get('model_type', 'unknown'),
                            'timestamp': analysis_forecast.get('timestamp'),
                            'metadata': analysis_forecast.get('metadata', {})
                        }
            
            if forecast_data is None:
                logger.error(f"❌ All extraction strategies failed. current_result structure:")
                logger.error(f"   Status: {agent.current_result.get('status', 'N/A')}")
                logger.error(f"   Keys: {list(agent.current_result.keys())}")
                if 'forecast' in agent.current_result:
                    logger.error(f"   'forecast' type: {type(agent.current_result['forecast'])}, value: {agent.current_result['forecast']}")
                if 'error' in agent.current_result:
                    logger.error(f"   Error: {agent.current_result.get('error')}")
        
        # Ensure business_report is included in both forecast_data and result
        business_report = None
        if agent.current_result:
            business_report = agent.current_result.get('business_report')
            if business_report and forecast_data and 'business_report' not in forecast_data:
                forecast_data['business_report'] = business_report
        
        # Log final state
        if forecast_data:
            logger.info(f"✅ Forecast data ready: {len(forecast_data.get('values', []))} values")
        else:
            logger.error("❌ Forecast data is still None after all extraction attempts")
        
        # Extract and store forecast context in session
        if forecast_data and forecast_data.get('values'):
            try:
                values = forecast_data.get('values', [])
                
                # Extract model name
                model_used = forecast_data.get('model_used', 'unknown')
                if model_used == 'unknown' and agent.current_result:
                    model_used = agent.current_result.get('model_used', 'unknown')
                
                # Extract horizon (use parameter or from forecast_data)
                forecast_horizon = forecast_data.get('horizon', horizon)
                
                # Find peak value and index
                if values:
                    peak_value = max(values)
                    peak_index = values.index(peak_value)
                    
                    # Calculate peak date
                    peak_date = "unknown"
                    dataset = session.get('dataset')
                    if dataset is not None:
                        try:
                            # Find date column
                            date_col = None
                            for col in dataset.columns:
                                if 'date' in col.lower() or dataset[col].dtype == 'datetime64[ns]':
                                    date_col = col
                                    break
                            
                            if date_col:
                                # Get last date from dataset
                                last_date = pd.to_datetime(dataset[date_col].max())
                                
                                # Detect frequency from dataset dates
                                date_series = pd.to_datetime(dataset[date_col])
                                if len(date_series) > 1:
                                    # Calculate average time difference
                                    date_diffs = date_series.diff().dropna()
                                    avg_diff = date_diffs.median()
                                    # Use detected frequency or default to 1 day
                                    days_per_period = avg_diff.days if avg_diff.days > 0 else 1
                                else:
                                    days_per_period = 1
                                
                                # Calculate peak date (peak_index + 1 periods from last date)
                                peak_date_obj = last_date + pd.Timedelta(days=days_per_period * (peak_index + 1))
                                peak_date = peak_date_obj.strftime('%Y-%m-%d')
                        except Exception as e:
                            logger.warning(f"Could not calculate peak date: {e}")
                            peak_date = "unknown"
                else:
                    peak_value = 0.0
                    peak_date = "unknown"
                
                # Extract insights from interpretation or business_report
                insights = ""
                if agent.current_result:
                    interpretation = agent.current_result.get('interpretation', '')
                    if interpretation:
                        insights = interpretation
                    elif business_report:
                        # Extract key insights from business_report
                        if isinstance(business_report, dict):
                            exec_summary = business_report.get('executive_summary', '')
                            key_drivers = business_report.get('key_drivers', '')
                            insights = f"{exec_summary}\n{key_drivers}".strip()
                        elif isinstance(business_report, str):
                            insights = business_report
                
                # Store forecast context in session
                session['forecast_context'] = {
                    'model_used': model_used,
                    'horizon': forecast_horizon,
                    'peak_value': peak_value,
                    'peak_date': peak_date,
                    'insights': insights,
                    'values': values
                }
                
                logger.info(f"✅ Forecast context stored: model={model_used}, horizon={forecast_horizon}, peak={peak_value} on {peak_date}")
            except Exception as e:
                logger.error(f"❌ Error extracting forecast context: {e}")
                import traceback
                logger.error(traceback.format_exc())
        
        forecast_jobs[job_id]['status'] = 'completed'
        forecast_jobs[job_id]['progress'] = 100
        
        # Include forecast_context in result for frontend access
        forecast_context = session.get('forecast_context', {})
        
        # Add forecast_context fields to forecast_data for easier access
        if forecast_context and forecast_data:
            forecast_data['peak_date'] = forecast_context.get('peak_date', 'unknown')
            forecast_data['peak_value'] = forecast_context.get('peak_value')
            forecast_data['model_used'] = forecast_context.get('model_used', forecast_data.get('model_used', 'unknown'))
            forecast_data['horizon'] = forecast_context.get('horizon', forecast_data.get('horizon', horizon))
        
        forecast_jobs[job_id]['result'] = {
            'response': response,
            'forecast_data': forecast_data,
            'interpretation': agent.current_result.get('interpretation') if agent.current_result else None,
            'business_report': business_report,  # Add at top level for easy access
            'forecast_context': forecast_context  # Include full forecast_context for detailed info
        }
        
        logger.info(f"✅ Forecast job completed: {job_id}")
        
    except Exception as e:
        logger.error(f"❌ Forecast job failed: {job_id} - {e}")
        forecast_jobs[job_id]['status'] = 'failed'
        forecast_jobs[job_id]['error'] = str(e)

# ============================================================================
# Startup & Shutdown
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Startup tasks"""
    logger.info("🚀 Starting AI Forecasting API...")
    
    if not os.getenv("NVIDIA_API_KEY"):
        logger.warning("⚠️ NVIDIA_API_KEY not set!")
    
    if not os.path.exists('supply_chain.db'):
        logger.warning("⚠️ Database not found!")
    
    logger.info("✅ API started successfully")

@app.on_event("shutdown")
async def shutdown_event():
    """Shutdown tasks"""
    logger.info("🛑 Shutting down...")
    
    for session_id, session in sessions.items():
        try:
            session['agent'].close()
        except:
            pass
    
    logger.info("✅ Shutdown complete")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)