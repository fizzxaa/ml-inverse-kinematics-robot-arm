Analytical and Machine Learning Based Inverse Kinematics for 3-DOF Planar Robotic Arm

1. Project Objective

This project implements and compares two inverse kinematics approaches for a 3-DOF robotic arm:
	•	Analytical geometric IK
	•	Neural network based IK

Both are deployed in C++ and evaluated under identical benchmark conditions.

The goal is to compare:
	•	Accuracy
	•	Inference time
	•	Robustness near workspace boundaries

⸻

2. System Architecture

C++ Analytical IK
        ↓
Dataset Generation
        ↓
Python Neural Network Training
        ↓
ONNX Model Export
        ↓
C++ ONNX Runtime Inference
        ↓
Unified Benchmark
        ↓
CSV Results + Visualization

This ensures fair comparison under the same forward kinematics and validation pipeline.

3. Robot Configuration
	•	DOF: 3 revolute joints
	•	Link lengths:
	•	L1 = 0.30 m
	•	L2 = 0.25 m
	•	L3 = 0.15 m
	•	Joint limits: [-180°, 180°]
	•	Workspace radius: ~0.7 m

Forward kinematics implemented using Eigen.


4. Repository Structure

robotic_arm_project/
│
├── cpp/
│   ├── include/           # Kinematics, ML IK, Benchmark headers
│   ├── src/               # C++ implementations
│   └── CMakeLists.txt
│
├── ml/
│   ├── train.py           # Model training
│   ├── analysis.py        # Visualization + failure analysis
│   └── model.onnx         # Exported trained model
│
├── build/                 # CMake build directory
│
└── README.md

5. Requirements

C++ Side
	•	C++17
	•	Eigen
	•	ONNX Runtime
	•	CMake

Python Side
	•	Python 3.9+
	•	numpy
	•	pandas
	•	matplotlib
	•	torch (for training)

6. Build Instructions (C++)

From project root:
mkdir -p build
cd build
cmake ../cpp
make

Run executable:
./robot_arm

Output:
	•	Analytical test results
	•	ML test results
	•	Benchmark summary
	•	results.csv generated in build directory

7. Running Python Analysis

From ml/ directory:

python analysis.py

This generates:
	1.	ML error histogram
	2.	Accuracy comparison
	3.	Inference time comparison
	4.	Target vs ML predicted scatter
	5.	Automatic failure case identification

8. Benchmark Summary (1000 Tests)

Analytical IK:
	•	Accuracy: 97.59%
    •   Collision-Free: 95.6853%
	•   Mean time: 0.0010 ms
	•	Deterministic solution

ML IK:
	•	Accuracy: 95.5584%
	•	Collision-Free: 97.7157%
	•	Valid (Accurate + Safe): 93.2741%
	•	Mean Error: 0.0225 m
	•	Mean Time: 0.01395 ms
	•	Max Error: 0.20346 m

Both satisfy real-time constraints.

9. Failure Case Analysis

A small number of ML predictions exhibit large position error despite analytical IK producing near-zero error.

	Index: 58
	•	Target Position: (-0.609151, -0.344518)
	•	ML Predicted Position: (-0.571647, -0.399059)
	•	ML Position Error: 0.0661903 m
	•	Analytical Error: ~1.11e-16 m

Technical Interpretation
	•	The target lies near the workspace boundary region.
	•	In this region, the inverse kinematics mapping becomes highly nonlinear.
	•	Small joint prediction deviations lead to amplified Cartesian position error.
	•	Training data density is lower near extreme configurations.
	•	The analytical solver remains numerically exact due to closed form geometric derivation.

System-Level Insight

This validates the hybrid design:
	•	ML provides fast approximate inference.
	•	Analytical IK guarantees exactness.
	•	Fallback mechanism ensures robustness for high-error cases.

10. Production Recommendation
	•	Use Analytical IK when geometry is known and solvable.
	•	Use ML IK when:
	•	Analytical solution unavailable
	•	Robot kinematics highly complex
	•	Fast approximation required

Recommended architecture:

Hybrid system
	1.	ML predicts joint angles
	2.	Forward kinematics validation
	3.	If error exceeds threshold → fallback to analytical solver

This ensures robustness and real-time capability.



11. Key Engineering Highlights
	•	Modular C++ architecture
	•	ONNX model deployment
	•	Real-time inference pipeline
	•	Unified benchmarking framework
	•	Quantitative failure case evaluation
	•	Visualization driven validation



12. How to Reproduce Results
	1.	Build and run C++ benchmark
	2.	Confirm results.csv generated
	3.	Run analysis.py
	4.	Review plots and failure analysis output


13. What This Demonstrates
	•	Strong C++ robotics fundamentals
	•	Practical ML deployment in C++
	•	System-level architecture design
	•	Comparative engineering evaluation
	•	Awareness of model failure behavior

