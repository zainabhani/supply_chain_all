# app/services/session_manager.py
"""
Session Manager - Centralized session management for the forecasting API
Manages session data, processed dataframes, validation status, and column purposes
"""

import logging
from typing import Dict, Any, Optional, List
import pandas as pd
from datetime import datetime

logger = logging.getLogger(__name__)


class SessionManager:
    """
    Centralized session management service
    Handles session storage, retrieval, and metadata management
    """
    
    def __init__(self, sessions_dict: Optional[Dict[str, Any]] = None):
        """
        Initialize SessionManager
        
        Args:
            sessions_dict: Optional external sessions dictionary to use (for integration with main.py)
        """
        # Use external dict if provided, otherwise create new one
        if sessions_dict is not None:
            self.sessions = sessions_dict
            logger.info("✅ SessionManager initialized with external sessions dictionary")
        else:
            self.sessions: Dict[str, Any] = {}
            logger.info("✅ SessionManager initialized with new sessions dictionary")
    
    def create_session(
        self, 
        session_id: str, 
        dataframe: pd.DataFrame,
        user_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Create a new session
        
        Args:
            session_id: Unique session identifier
            dataframe: Initial dataframe for the session
            user_id: Optional user identifier
            metadata: Optional additional metadata
            
        Returns:
            True if session created successfully
        """
        try:
            self.sessions[session_id] = {
                "dataframe": dataframe,
                "created_at": datetime.now(),
                "user_id": user_id,
                "metadata": metadata or {},
                "processed_df": None,
                "validation_status": None,
                "column_purposes": {}
            }
            logger.info(f"✅ Session created: {session_id} ({len(dataframe)} rows)")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to create session {session_id}: {e}")
            return False
    
    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Get session data
        
        Args:
            session_id: Session identifier
            
        Returns:
            Session dictionary or None if not found
            Note: Provides compatibility layer for "dataset" -> "dataframe" mapping
        """
        session = self.sessions.get(session_id)
        if not session:
            return None
        
        # Compatibility: If session has "dataset" but routers expect "dataframe"
        # Normalize the session to always have "dataframe" key
        if "dataset" in session and "dataframe" not in session:
            # Create a copy with normalized keys
            normalized_session = dict(session)
            normalized_session["dataframe"] = session["dataset"]
            return normalized_session
        
        return session
    
    def session_exists(self, session_id: str) -> bool:
        """Check if session exists"""
        return session_id in self.sessions
    
    def delete_session(self, session_id: str) -> bool:
        """
        Delete a session
        
        Args:
            session_id: Session identifier
            
        Returns:
            True if deleted successfully
        """
        if session_id in self.sessions:
            del self.sessions[session_id]
            logger.info(f"✅ Session deleted: {session_id}")
            return True
        return False
    
    def set_processed_df(self, session_id: str, processed_df: pd.DataFrame) -> bool:
        """
        Store processed dataframe
        
        Args:
            session_id: Session identifier
            processed_df: Processed pandas DataFrame
            
        Returns:
            True if stored successfully
        """
        if session_id not in self.sessions:
            logger.warning(f"⚠️ Session {session_id} not found, cannot store processed_df")
            return False
        
        try:
            self.sessions[session_id]["processed_df"] = processed_df
            logger.info(f"✅ Stored processed_df for session {session_id} ({len(processed_df)} rows)")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to store processed_df for session {session_id}: {e}")
            return False
    
    def get_processed_df(self, session_id: str) -> Optional[pd.DataFrame]:
        """
        Get processed dataframe
        
        Args:
            session_id: Session identifier
            
        Returns:
            Processed DataFrame or None if not found
        """
        session = self.get_session(session_id)
        if not session:
            return None
        
        processed_df = session.get("processed_df")
        if processed_df is not None:
            logger.debug(f"✅ Retrieved processed_df for session {session_id}")
        return processed_df
    
    def set_validation_status(
        self, 
        session_id: str, 
        is_valid: bool, 
        warnings: Optional[List[str]] = None, 
        critical: Optional[List[str]] = None
    ) -> bool:
        """
        Store validation status
        
        Args:
            session_id: Session identifier
            is_valid: Whether the data is valid
            warnings: Optional list of warning messages
            critical: Optional list of critical issues
            
        Returns:
            True if stored successfully
        """
        if session_id not in self.sessions:
            logger.warning(f"⚠️ Session {session_id} not found, cannot store validation status")
            return False
        
        try:
            self.sessions[session_id]["validation_status"] = {
                "is_valid": is_valid,
                "warnings": warnings or [],
                "critical_issues": critical or []
            }
            logger.info(f"✅ Stored validation status for session {session_id}: valid={is_valid}")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to store validation status for session {session_id}: {e}")
            return False
    
    def get_validation_status(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Get validation status
        
        Args:
            session_id: Session identifier
            
        Returns:
            Validation status dictionary or None if not found
        """
        session = self.get_session(session_id)
        if not session:
            return None
        
        validation_status = session.get("validation_status")
        return validation_status
    
    def set_column_purposes(self, session_id: str, purposes: Dict[str, str]) -> bool:
        """
        Store column purposes (date_col, target_col, etc.)
        
        Args:
            session_id: Session identifier
            purposes: Dictionary mapping purpose names to column names
                     e.g., {"date_col": "WorkDate", "target_col": "TotalRevenue"}
        
        Returns:
            True if stored successfully
        """
        if session_id not in self.sessions:
            logger.warning(f"⚠️ Session {session_id} not found, cannot store column purposes")
            return False
        
        try:
            self.sessions[session_id]["column_purposes"] = purposes
            logger.info(f"✅ Stored column purposes for session {session_id}: {list(purposes.keys())}")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to store column purposes for session {session_id}: {e}")
            return False
    
    def get_column_purposes(self, session_id: str) -> Dict[str, str]:
        """
        Get column purposes
        
        Args:
            session_id: Session identifier
            
        Returns:
            Dictionary of column purposes (empty dict if not found)
        """
        session = self.get_session(session_id)
        if not session:
            return {}
        
        return session.get("column_purposes", {})
    
    def update_session_metadata(self, session_id: str, metadata: Dict[str, Any]) -> bool:
        """
        Update session metadata
        
        Args:
            session_id: Session identifier
            metadata: Dictionary of metadata to update
            
        Returns:
            True if updated successfully
        """
        if session_id not in self.sessions:
            return False
        
        try:
            if "metadata" not in self.sessions[session_id]:
                self.sessions[session_id]["metadata"] = {}
            self.sessions[session_id]["metadata"].update(metadata)
            return True
        except Exception as e:
            logger.error(f"❌ Failed to update metadata for session {session_id}: {e}")
            return False
    
    def get_all_sessions(self) -> Dict[str, Any]:
        """
        Get all sessions (for debugging/admin purposes)
        
        Returns:
            Dictionary of all sessions
        """
        return self.sessions.copy()
    
    def clear_all_sessions(self) -> int:
        """
        Clear all sessions
        
        Returns:
            Number of sessions cleared
        """
        count = len(self.sessions)
        self.sessions.clear()
        logger.info(f"✅ Cleared {count} sessions")
        return count


# Global instance (will be initialized by dependency injection)
_session_manager_instance: Optional[SessionManager] = None


def get_session_manager_instance() -> SessionManager:
    """
    Get or create global SessionManager instance
    This will be initialized from main.py's sessions dictionary
    """
    global _session_manager_instance
    if _session_manager_instance is None:
        # Import main.py's sessions dict
        try:
            from app.api.main import sessions
            _session_manager_instance = SessionManager(sessions_dict=sessions)
            logger.info("✅ SessionManager initialized with main.py sessions")
        except ImportError:
            # Fallback: create new instance
            _session_manager_instance = SessionManager()
            logger.warning("⚠️ Could not import sessions from main.py, using new instance")
    
    return _session_manager_instance

