"""
Flask application factory.
"""
from flask import Flask
import os
from dotenv import load_dotenv
from app.models import init_db
from app.routes import health_bp, pipeline_bp
from app.utils.logger import setup_logger

logger = setup_logger(__name__)


def create_app(config_name: str = 'production') -> Flask:
    """
    Create and configure the Flask application.
    
    Args:
        config_name: Configuration environment ('development', 'testing', 'production').
        
    Returns:
        Configured Flask app instance.
    """
    # Load environment variables
    load_dotenv()
    
    app = Flask(__name__)
    
    # Configuration
    app.config['JSON_SORT_KEYS'] = False
    
    # Database configuration
    database_url = os.getenv(
        'DATABASE_URL',
        'postgresql://pipeline_user:pipeline_password@localhost:5432/pipeline_db'
    )
    
    # Initialize database
    try:
        engine, SessionLocal = init_db(database_url)
        app.db_engine = engine
        app.db_session_factory = SessionLocal
        logger.info("Database connection initialized")
    except Exception as e:
        logger.error(f"Failed to initialize database: {str(e)}")
        if config_name != 'testing':
            raise
    
    # Register blueprints
    app.register_blueprint(health_bp)
    app.register_blueprint(pipeline_bp)
    
    logger.info(f"Flask application created (config: {config_name})")
    
    return app
