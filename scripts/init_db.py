from backend.app.db import init_tables
if __name__ == "__main__":
    init_tables()
    print("DermaVision tables initialized. Existing legacy accounts were not imported.")
