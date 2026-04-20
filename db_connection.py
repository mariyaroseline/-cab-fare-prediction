from sqlalchemy import create_engine

# Replace with your actual credentials
DB_USER = "root"
DB_PASSWORD = "Irene"   # Replace with your MySQL password
DB_HOST = "localhost"
DB_NAME = "cab_fare_db"

# Create SQLAlchemy engine
engine = create_engine(
    f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}/{DB_NAME}"
)