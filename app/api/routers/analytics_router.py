"""
Analytics Router - REST API endpoints for analytics
"""
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd

from app.services.analytics_service import AnalyticsService
from app.services.session_manager import SessionManager
from app.api.dependencies import get_session_manager

router = APIRouter(prefix="/api/v1/analytics", tags=["analytics"])

# Create singleton instance of AnalyticsService
_analytics_service = AnalyticsService(visualization_backend='plotly')

class BasicStatsRequest(BaseModel):
    session_id: str
    columns: Optional[List[str]] = None

class CorrelationRequest(BaseModel):
    session_id: str
    columns: Optional[List[str]] = None

class OutliersRequest(BaseModel):
    session_id: str
    column: str
    method: str = "iqr"

class VisualizationRequest(BaseModel):
    session_id: str
    chart_type: str
    x_column: Optional[str] = None
    y_column: Optional[str] = None
    columns: Optional[List[str]] = None

@router.post("/basic_stats")
async def calculate_basic_stats(
    request: BasicStatsRequest,
    session_manager: SessionManager = Depends(get_session_manager)
):
    """Calculate basic statistics for columns"""
    try:
        session = session_manager.get_session(request.session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        dataframe = session.get("dataframe")
        dataset = session.get("dataset")
        df = dataframe if dataframe is not None else dataset
        if df is None:
            raise HTTPException(status_code=404, detail="No dataframe found in session")
        
        result = _analytics_service.calculate_basic_stats(df, columns=request.columns)
        
        if not result.get("success"):
            raise HTTPException(status_code=400, detail=result.get("error", "Unknown error"))
        
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/correlation")
async def calculate_correlation(
    request: CorrelationRequest,
    session_manager: SessionManager = Depends(get_session_manager)
):
    """Calculate correlation matrix"""
    try:
        session = session_manager.get_session(request.session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        dataframe = session.get("dataframe")
        dataset = session.get("dataset")
        df = dataframe if dataframe is not None else dataset
        if df is None:
            raise HTTPException(status_code=404, detail="No dataframe found in session")
        
        result = _analytics_service.calculate_correlation(df, columns=request.columns)
        
        if not result.get("success"):
            raise HTTPException(status_code=400, detail=result.get("error", "Unknown error"))
        
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/outliers")
async def detect_outliers(
    request: OutliersRequest,
    session_manager: SessionManager = Depends(get_session_manager)
):
    """Detect outliers in a column"""
    try:
        session = session_manager.get_session(request.session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        dataframe = session.get("dataframe")
        dataset = session.get("dataset")
        df = dataframe if dataframe is not None else dataset
        if df is None:
            raise HTTPException(status_code=404, detail="No dataframe found in session")
        
        result = _analytics_service.detect_outliers(df, column=request.column, method=request.method)
        
        if not result.get("success"):
            raise HTTPException(status_code=400, detail=result.get("error", "Unknown error"))
        
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/visualization")
async def generate_visualization(
    request: VisualizationRequest,
    session_manager: SessionManager = Depends(get_session_manager)
):
    """Generate visualization"""
    try:
        session = session_manager.get_session(request.session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        dataframe = session.get("dataframe")
        dataset = session.get("dataset")
        df = dataframe if dataframe is not None else dataset
        if df is None:
            raise HTTPException(status_code=404, detail="No dataframe found in session")
        
        result = _analytics_service.generate_visualization(
            df, 
            chart_type=request.chart_type,
            x_column=request.x_column,
            y_column=request.y_column,
            columns=request.columns,
            return_format='base64'  # Return base64 for ForecastWithAPI.py compatibility
        )
        
        if not result.get("success"):
            raise HTTPException(status_code=400, detail=result.get("error", "Unknown error"))
        
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

