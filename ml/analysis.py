import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("../cpp/build/results.csv")

analytical = df[df["method"] == "analytical"].reset_index(drop=True)
ml = df[df["method"] == "ml"].reset_index(drop=True)

# ----------------------------
# 1️⃣ ML Error Distribution
# ----------------------------
plt.figure()
plt.hist(ml["error"], bins=50)
plt.title("ML Position Error Distribution")
plt.xlabel("Position Error (m)")
plt.ylabel("Frequency")
plt.show()

# ----------------------------
# 2️⃣ Accuracy Comparison
# ----------------------------
success_rates = [
    analytical["accurate"].mean() * 100,
    ml["accurate"].mean() * 100
]

plt.figure()
plt.bar(["Analytical", "ML"], success_rates)
plt.title("Accuracy Comparison")
plt.ylabel("Success Rate (%)")
plt.show()

# ----------------------------
# 3️⃣ Time Comparison
# ----------------------------
mean_times = [
    analytical["time"].mean(),
    ml["time"].mean()
]

plt.figure()
plt.bar(["Analytical", "ML"], mean_times)
plt.title("Inference Time Comparison")
plt.ylabel("Time (ms)")
plt.show()

# ----------------------------
# 4️⃣ Real Target vs Prediction Scatter
# ----------------------------
plt.figure()
plt.scatter(ml["target_x"], ml["target_y"], alpha=0.4, label="Target")
plt.scatter(ml["pred_x"], ml["pred_y"], alpha=0.4, label="ML Predicted")

plt.legend()
plt.title("Target vs ML Predicted Positions")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()

# ----------------------------
# 5️⃣ Failure Analysis
# ----------------------------

ml_fail = ml[ml["error"] > 0.05]

print("\n===== FAILURE ANALYSIS =====")
print("Total ML samples:", len(ml))
print("ML failures (error > 0.05):", len(ml_fail))

if len(ml_fail) > 0:
    print("\nTop 5 Failure Cases:\n")
    for i in ml_fail.index[:5]:
        print("Index:", i)
        print("Target:", 
            (ml.loc[i, "target_x"], ml.loc[i, "target_y"]))
        print("Predicted:", 
            (ml.loc[i, "pred_x"], ml.loc[i, "pred_y"]))
        print("ML error:", ml.loc[i, "error"])
        print("Analytical error:", analytical.loc[i, "error"])
        print("----")