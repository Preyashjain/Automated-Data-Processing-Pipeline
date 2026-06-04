"""
Health check routes.
"""
from flask import Blueprint, jsonify

health_bp = Blueprint('health', __name__)


@health_bp.route('/health', methods=['GET'])
def health_check():
    """
    Health check endpoint.
    
    Returns:
        JSON response with status.
    """
    return jsonify({
        'status': 'healthy',
        'data': {'message': 'Pipeline service is running'},
        'error': None,
    }), 200
