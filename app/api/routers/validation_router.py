"""
Validation Router - REST API endpoints for validation
"""
from fastapi import APIRouter, HTTPException, Depends

from app.services.validation_service import ValidationService
from app.services.session_manager import SessionManager
from app.api.dependencies import get_session_manager

router = APIRouter(prefix="/api/v1/validation", tags=["validation"])

@router.get("/status/{session_id}")
async def get_validation_status(
    session_id: str,
    session_manager: SessionManager = Depends(get_session_manager)
):
    """Get validation status for session"""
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
            logger.error(f"❌ No dataframe/dataset found in session. Available keys: {list(session.keys())}")
            raise HTTPException(status_code=404, detail="No dataframe found in session")
        
        result = ValidationService.get_validation_status(df)
        
        if not result.get("success"):
            raise HTTPException(status_code=400, detail=result.get("error", "Unknown error"))
        
        # Add processed data preview if valid
        if result.get("is_valid"):
            result["processed_data_preview"] = df.head(100).to_dict('records')
        
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

