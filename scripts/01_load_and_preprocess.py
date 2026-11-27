#!/usr/bin/env python3
"""
STEP 1: Load MAT files, attach labels, add UTM + web-mercator coords.
Saves: data/processed/df_full.pkl
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from src.data.mat_loader import load_full_pipeline
from src.utils.gpu_utils import set_seeds
from rich.console import Console

console = Console()

def main():
    set_seeds(42)
    data_dir = Path("data/raw")
    out_dir  = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    console.print("[bold cyan]Step 1: Load and preprocess MAT files[/bold cyan]")
    df = load_full_pipeline(data_dir)

    out_path = out_dir / "df_full.pkl"
    df.to_pickle(str(out_path))
    console.print(f"[green]Saved: {out_path}  shape={df.shape}[/green]")

    console.print("\n[bold]Summary:[/bold]")
    console.print(f"  Total GPS points: {len(df):,}")
    console.print(f"  Vehicles: {df['vehicle_id'].nunique()}")
    console.print(f"  Types: {df['vehicle_type'].value_counts().to_dict()}")
    console.print(f"  In-field: {df['infield'].sum():,}  Off-field: {(df['infield']==0).sum():,}")
    console.print(f"  Date range: {df['time_str'].min()} → {df['time_str'].max()}")

if __name__ == "__main__":
    main()
