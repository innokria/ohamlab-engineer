import argparse
from huggingface_hub import HfApi
p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--csv',default='datasets/seed.csv');a=p.parse_args()
api=HfApi();api.create_repo(a.repo,repo_type='dataset',private=True,exist_ok=True);api.upload_file(path_or_fileobj=a.csv,path_in_repo='train.csv',repo_id=a.repo,repo_type='dataset')
