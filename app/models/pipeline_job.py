"""
Pipeline job ORM model using SQLAlchemy.
"""
from datetime import datetime
from typing import Optional
import uuid
from sqlalchemy import Column, String, Integer, Float, DateTime, create_engine
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import declarative_base, Session

Base = declarative_base()


class PipelineJob(Base):
    """
    Represents a pipeline execution job in the database.
    
    Attributes:
        id: Unique job identifier (UUID).
        status: Current job status (pending, running, complete, failed).
        total_records: Number of records processed.
        accuracy_estimate: Estimated accuracy of classification (0-1).
        report_path: Path to the generated report JSON file.
        created_at: Timestamp when job was created.
        completed_at: Timestamp when job was completed.
        error_message: Error details if job failed.
    """
    __tablename__ = 'pipeline_jobs'
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    status = Column(String(20), nullable=False, default='pending')
    total_records = Column(Integer, nullable=False)
    accuracy_estimate = Column(Float, nullable=True)
    report_path = Column(String(255), nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    error_message = Column(String, nullable=True)
    
    def to_dict(self) -> dict:
        """Convert job to dictionary representation."""
        return {
            'id': str(self.id),
            'status': self.status,
            'total_records': self.total_records,
            'accuracy_estimate': self.accuracy_estimate,
            'report_path': self.report_path,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'completed_at': self.completed_at.isoformat() if self.completed_at else None,
            'error_message': self.error_message,
        }


def init_db(database_url: str) -> tuple:
    """
    Initialize database engine and session factory.
    
    Args:
        database_url: PostgreSQL connection string.
        
    Returns:
        Tuple of (engine, Session factory).
    """
    engine = create_engine(database_url, pool_pre_ping=True)
    Base.metadata.create_all(engine)
    from sqlalchemy.orm import sessionmaker
    SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
    return engine, SessionLocal
