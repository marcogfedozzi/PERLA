import argparse
from collections import defaultdict
import wandb
from typing import Optional

def parse_args():
    parser = argparse.ArgumentParser(description="Group W&B runs by configuration parameters.")
    parser.add_argument("--entity", type=str, required=True, help="W&B entity (username or team name)")
    parser.add_argument("--project", type=str, required=True, help="W&B project name")
    parser.add_argument("--after", type=str, required=False, help="YYYY-MM-DD time of creation")
    return parser.parse_args()

def group_runs(entity: str, project: str, after: Optional[str] = None) -> dict:
    api = wandb.Api()
    filt = {
        "$and": [
            {"state": "finished"},
        ]
    }

    if after is not None:
        filt["$and"].append({"created_at": {"$gt": after}})

    runs = api.runs(f"{entity}/{project}")
    
    # Structure: dict[tuple, list[dict]]
    grouped_runs = defaultdict(list)
    
    for run in runs:
        # wandb flattens nested configs into dot-notation dictionary keys
        config = run.config

        
        # Safely extract config keys using fallback values if missing
        load_path = config["module"]["load_path"]
        if load_path is not None:
            load_path = load_path.split('/')[-3]
        train_backbone = config["module"]["train_backbone"]
        pretrained_run_id = config["module"]["run_id"]
        
        group_key = (
            ("load_path", load_path),
            ("train_backbone", train_backbone),
            ("run_id", pretrained_run_id)
        )
        
        # Store run object metadata or ID under its group
        grouped_runs[group_key].append({
            "id": run.id,
            "name": run.name,
            "state": run.state
        })
        
    return dict(grouped_runs)

if __name__ == "__main__":
    args = parse_args()
    
    print(f"Fetching runs for {args.entity}/{args.project}...")
    grouped = group_runs(args.entity, args.project, args.after)
    
    # Print summary of groups found
    print(f"\nFound {len(grouped)} distinct groups:\n")
    for group_key, runs in grouped.items():
        print(f"Group key: {dict(group_key)}")
        print(f"  └─ Contains {len(runs)} runs: {[r['id'] for r in runs]}\n")