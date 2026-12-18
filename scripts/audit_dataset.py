import argparse,json
from pathlib import Path
from ml.dataset import audit_dataset
from backend.app.config import settings
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,default=settings.data_dir);a=p.parse_args()
    print(json.dumps(audit_dataset(a.data),indent=2))
