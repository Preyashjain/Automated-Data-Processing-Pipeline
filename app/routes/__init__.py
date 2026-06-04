"""
Routes package.
"""
from app.routes.health import health_bp
from app.routes.pipeline import pipeline_bp

__all__ = ['health_bp', 'pipeline_bp']
