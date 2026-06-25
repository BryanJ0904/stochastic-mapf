import pandas as pd
import matplotlib.pyplot as plt


# Load Excel file
df = pd.read_excel("evaluation_results.xlsx")

# Aggregate in case there are multiple runs per num_agents
df_grouped = df.groupby("num_agents").agg({
    "success_rate": "mean",
    "mean_makespan": "mean",
    "mean_soc": "mean",
    "mean_compute_time": "mean"
}).reset_index()

# Create plot
plt.figure(figsize=(10, 6))

plt.plot(
    df_grouped["num_agents"],
    df_grouped["success_rate"],
    marker="o",
    label="Success Rate"
)

plt.plot(
    df_grouped["num_agents"],
    df_grouped["mean_makespan"],
    marker="o",
    label="Mean Makespan"
)

plt.plot(
    df_grouped["num_agents"],
    df_grouped["mean_soc"],
    marker="o",
    label="Mean SOC"
)

plt.plot(
    df_grouped["num_agents"],
    df_grouped["mean_compute_time"],
    marker="o",
    label="Mean Compute Time"
)

plt.xlabel("Number of Agents")
plt.ylabel("Metric Value")
plt.title("MAPF Evaluation Results")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()