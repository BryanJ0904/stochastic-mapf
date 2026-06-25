from stt_mapf.grid import Grid

if __name__ == "__main__":
    # Initiate grid
    grid = Grid("scenario3.yaml")

    print("\n" + "=" * 60)
    print(f"MAPF Evaluator ({grid.interface.scenario_name})")
    print("=" * 60)
    vis = grid.interface
    vis.start(grid=grid, interface=True, eval_trials=100)