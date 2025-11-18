# app/api/dependencies.py
"""
FastAPI Dependencies
"""
import logging
from app.services.session_manager import SessionManager

logger = logging.getLogger(__name__)

# Singleton instance
_session_manager = None


def get_session_manager() -> SessionManager:
    """Get or create SessionManager instance"""
    global _session_manager
    if _session_manager is None:
        # Try to use main.py's sessions dictionary if available
        # Use lazy import to avoid circular dependency issues
        try:
            # Import at runtime to avoid circular import
            import app.api.main as main_module
            if hasattr(main_module, 'sessions'):
                _session_manager = SessionManager(sessions_dict=main_module.sessions)
                logger = logging.getLogger(__name__)
                logger.info("✅ SessionManager initialized with main.py sessions dictionary")
            else:
                _session_manager = SessionManager()
        except (ImportError, AttributeError) as e:
            # Fallback: create new instance
            _session_manager = SessionManager()
            logger = logging.getLogger(__name__)
            logger.warning(f"⚠️ Could not import sessions from main.py, using new instance: {e}")
    return _session_manager

