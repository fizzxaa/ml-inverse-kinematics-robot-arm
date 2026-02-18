import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split

# ==============================
# Assignment Parameters
# ==============================

L1 = 0.3
L2 = 0.25
L3 = 0.15
WORKSPACE_RADIUS = 0.7

DEVICE = torch.device("cpu")

# ==============================
# Analytical IK (MATCHES C++)
# ==============================

def analytical_inverse(x, y):

    solutions = []

    r2 = x*x + y*y
    L2_eff = L2 + L3

    cos_q2 = (r2 - L1**2 - L2_eff**2) / (2 * L1 * L2_eff)

    if abs(cos_q2) > 1.0:
        return []

    sin_q2 = np.sqrt(1 - cos_q2*cos_q2)

    for s in [sin_q2, -sin_q2]:

        q2 = np.arctan2(s, cos_q2)

        k1 = L1 + L2_eff * np.cos(q2)
        k2 = L2_eff * np.sin(q2)

        q1 = np.arctan2(y, x) - np.arctan2(k2, k1)

        q3 = 0.0

        solutions.append([q1, q2, q3])

    return solutions


# ==============================
# Dataset Generation (TASK SPACE)
# ==============================

def generate_dataset(n_samples=60000):

    X = []
    Y = []

    while len(X) < n_samples:

        x = np.random.uniform(-WORKSPACE_RADIUS, WORKSPACE_RADIUS)
        y = np.random.uniform(-WORKSPACE_RADIUS, WORKSPACE_RADIUS)

        if np.sqrt(x*x + y*y) > WORKSPACE_RADIUS:
            continue

        sols = analytical_inverse(x, y)

        if len(sols) == 0:
            continue

        # Choose consistent branch (same as C++)
        q = sols[0]

        X.append([x, y, 0.0])
        Y.append(q)

    return np.array(X), np.array(Y)


# ==============================
# Forward Kinematics
# ==============================

def forward_np(q):
    q1, q2, q3 = q
    x = L1*np.cos(q1) + L2*np.cos(q1+q2) + L3*np.cos(q1+q2+q3)
    y = L1*np.sin(q1) + L2*np.sin(q1+q2) + L3*np.sin(q1+q2+q3)
    return np.array([x, y, 0.0])


def forward_torch(q):
    q1 = q[:, 0]
    q2 = q[:, 1]
    q3 = q[:, 2]

    x = L1*torch.cos(q1) + L2*torch.cos(q1+q2) + L3*torch.cos(q1+q2+q3)
    y = L1*torch.sin(q1) + L2*torch.sin(q1+q2) + L3*torch.sin(q1+q2+q3)

    return torch.stack([x, y, torch.zeros_like(x)], dim=1)


# ==============================
# Generate Data
# ==============================

print("Generating dataset...")
X, Y = generate_dataset(60000)

X_train, X_temp, Y_train, Y_temp = train_test_split(X, Y, test_size=0.3)
X_val, X_test, Y_val, Y_test = train_test_split(X_temp, Y_temp, test_size=0.5)

print("Train:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))


# ==============================
# Normalization
# ==============================

X_mean = X_train.mean(axis=0)
X_std = X_train.std(axis=0)
Y_mean = Y_train.mean(axis=0)
Y_std = Y_train.std(axis=0)

X_std[X_std < 1e-8] = 1.0
Y_std[Y_std < 1e-8] = 1.0

X_train = (X_train - X_mean) / X_std
X_val = (X_val - X_mean) / X_std
X_test = (X_test - X_mean) / X_std

Y_train = (Y_train - Y_mean) / Y_std
Y_val = (Y_val - Y_mean) / Y_std
Y_test = (Y_test - Y_mean) / Y_std

X_train = torch.tensor(X_train, dtype=torch.float32).to(DEVICE)
Y_train = torch.tensor(Y_train, dtype=torch.float32).to(DEVICE)
X_val = torch.tensor(X_val, dtype=torch.float32).to(DEVICE)
Y_val = torch.tensor(Y_val, dtype=torch.float32).to(DEVICE)
X_test = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
Y_test = torch.tensor(Y_test, dtype=torch.float32).to(DEVICE)


# ==============================
# Neural Network
# ==============================

class IKNet(nn.Module):
    def __init__(self):
        super(IKNet, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(3, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),

            nn.Linear(256, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 3)
        )

    def forward(self, x):
        return self.model(x)


model = IKNet().to(DEVICE)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0005)

print("Starting training...")

epochs = 150
batch_size = 512

for epoch in range(epochs):

    model.train()
    permutation = torch.randperm(X_train.size(0))

    total_loss = 0

    for i in range(0, X_train.size(0), batch_size):

        indices = permutation[i:i+batch_size]
        x_batch = X_train[indices]
        y_batch = Y_train[indices]

        optimizer.zero_grad()

        pred = model(x_batch)

        joint_loss = criterion(pred, y_batch)

        pred_denorm = pred * torch.tensor(Y_std, dtype=torch.float32) + torch.tensor(Y_mean, dtype=torch.float32)
        fk_pred = forward_torch(pred_denorm)

        x_denorm = x_batch * torch.tensor(X_std, dtype=torch.float32) + torch.tensor(X_mean, dtype=torch.float32)

        fk_loss = torch.mean((fk_pred - x_denorm)**2)

        loss = joint_loss + 5.0 * fk_loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    if (epoch+1) % 15 == 0:
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val)
            val_loss = criterion(val_pred, Y_val)
        print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {total_loss:.4f} | Val Joint Loss: {val_loss.item():.6f}")

print("Training complete.")


# ==============================
# Evaluation
# ==============================

model.eval()
with torch.no_grad():

    pred_test = model(X_test)

    pred_denorm = pred_test * torch.tensor(Y_std) + torch.tensor(Y_mean)
    true_denorm = Y_test * torch.tensor(Y_std) + torch.tensor(Y_mean)

    joint_rmse = torch.sqrt(torch.mean((pred_denorm - true_denorm)**2))

    fk_pred = forward_torch(pred_denorm)
    fk_true = forward_torch(true_denorm)

    ee_rmse = torch.sqrt(torch.mean((fk_pred - fk_true)**2))

    print("Joint RMSE (radians):", joint_rmse.item())
    print("End Effector RMSE (meters):", ee_rmse.item())


# ==============================
# Save Model
# ==============================

torch.save({
    'model_state_dict': model.state_dict(),
    'X_mean': X_mean,
    'X_std': X_std,
    'Y_mean': Y_mean,
    'Y_std': Y_std
}, "ik_model.pth")

print("\n=== NORMALIZATION VALUES ===")
print("X_mean =", X_mean)
print("X_std  =", X_std)
print("Y_mean =", Y_mean)
print("Y_std  =", Y_std)
print("Model saved as ik_model.pth")


# ==============================
# Export ONNX
# ==============================
import torch

model.eval()

dummy_input = torch.randn(1, 3)

torch.onnx.export(
    model,
    dummy_input,
    "ik_model.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=18,
    do_constant_folding=True
)

print("ONNX model exported successfully.")