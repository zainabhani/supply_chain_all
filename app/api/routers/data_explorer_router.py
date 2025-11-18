"""
Data Explorer Router - REST API endpoints for data exploration
"""
from fastapi import APIRouter, HTTPException, Depends, Query
from typing import Optional

from app.services.data_explorer_service import DataExplorerService
from app.services.session_manager import SessionManager
from app.api.dependencies import get_session_manager

router = APIRouter(prefix="/api/v1/data", tags=["data_explorer"])

@router.get("/overview/{session_id}")
async def get_overview(
    session_id: str,
    session_manager: SessionManager = Depends(get_session_manager)
):
    """Get dataset overview"""
    import logging
    logger = logging.getLogger(__name__)
    
    try:
        session = session_manager.get_session(session_id)
        logger.info(f"🔍 Session retrieved for {session_id}: keys={list(session.keys()) if session else 'None'}")
        
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        # Try both 'dataframe' and 'dataset' keys
        dataframe = session.get("dataframe")
        dataset = session.get("dataset")
        df = dataframe if dataframe is not None else dataset
        if df is None:
            logger.error(f"❌ No dataframe/dataset found in session. Available keys: {list(session.keys())}")
            raise HTTPException(status_code=404, detail="No dataframe found in session")
        
        logger.info(f"✅ DataFrame retrieved: shape={df.shape if hasattr(df, 'shape') else 'N/A'}")
        result = DataExplorerService.get_overview(df)
        
        if not result.get("success"):
            raise HTTPException(status_code=400, detail=result.get("error", "Unknown error"))
        
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error in get_overview: {type(e).__name__}: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")

@router.get("/statistics/{session_id}")
async def get_statistics(
    session_id: str,
    session_manager: SessionManager = Depends(get_session_manager)
):
    """Get descriptive statistics"""
    import logging
    logger = logging.getLogger(__name__)
    
    try:
        session = session_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        dataframe = session.get("dataframe")
        dataset = session.get("dataset")
        df = dataframe if dataframe is not None else dataset
        if df is None:
            raise HTTPException(status_code=404, detail="No dataframe found in session")
        
        result = DataExplorerService.get_statistics(df)
        
        if not result.get("success"):
            raise HTTPException(status_code=400, detail=result.get("error", "Unknown error"))
        
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error in get_statistics: {type(e).__name__}: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")

@router.get("/missing/{session_id}")
async def get_missing_data(
    session_id: str,
    session_manager: SessionManager = Depends(get_session_manager)
):
    """Get missing data analysis"""
    try:
        session = session_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        dataframe = session.get("dataframe")
        dataset = session.get("dataset")
        df = dataframe if dataframe is not None else dataset
        if df is None:
            raise HTTPException(status_code=404, detail="No dataframe found in session")
        
        result = DataExplorerService.get_missing_data_analysis(df)
        
        if not result.get("success"):
            raise HTTPException(status_code=400, detail=result.get("error", "Unknown error"))
        
        return result
    except HTTPException:
        raise
    except Exception as e:
        import logging
        logger = logging.getLogger(__name__)
        logger.error(f"❌ Error in get_missing_data: {type(e).__name__}: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")

@router.get("/distributions/{session_id}")
async def get_distributions(
    session_id: str,
    column: str = Query(..., description="Column name"),
    session_manager: SessionManager = Depends(get_session_manager)
):
    """Get distribution data for a column"""
    try:
        session = session_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        dataframe = session.get("dataframe")
        dataset = session.get("dataset")
        df = dataframe if dataframe is not None else dataset
        if df is None:
            raise HTTPException(status_code=404, detail="No dataframe found in session")
        
        result = DataExplorerService.get_distribution_data(df, column)
        
        if not result.get("success"):
            raise HTTPException(status_code=400, detail=result.get("error", "Unknown error"))
        
        return result
    except HTTPException:
        raise
    except Exception as e:
        import logging
        logger = logging.getLogger(__name__)
        logger.error(f"❌ Error in get_distributions: {type(e).__name__}: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")

@router.get("/correlations/{session_id}")
async def get_correlations(
    session_id: str,
    session_manager: SessionManager = Depends(get_session_manager)
):
    """Get correlation matrix"""
    try:
        session = session_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        dataframe = session.get("dataframe")
        dataset = session.get("dataset")
        df = dataframe if dataframe is not None else dataset
        if df is None:
            raise HTTPException(status_code=404, detail="No dataframe found in session")
        
        result = DataExplorerService.get_correlation_matrix(df)
        
        if not result.get("success"):
            raise HTTPException(status_code=400, detail=result.get("error", "Unknown error"))
        
        return result
    except HTTPException:
        raise
    except Exception as e:
        import logging
        logger = logging.getLogger(__name__)
        logger.error(f"❌ Error in get_correlations: {type(e).__name__}: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")

