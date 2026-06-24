import os
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from env import StudentEnv
import warnings
warnings.filterwarnings("ignore")
DATASET_PATH = "student_study_hours.csv"

if not os.path.exists(DATASET_PATH):
    print("Generating mock dataset dataset...")
    np.random.seed(42)
    hours = np.random.uniform(0.5, 6.0, 1000)
    scores = np.random.uniform(40.0, 100.0, 1000)
    df = pd.DataFrame({"Hours": np.round(hours, 1), "Scores": np.round(scores, 1)})
    df.to_csv(DATASET_PATH, index=False)

df = pd.read_csv(DATASET_PATH)
X = df[["Hours", "Scores"]].values

print("Training Unsupervised Clustering...")
kmeans = KMeans(n_clusters=3, random_state=42, n_init='auto')
cluster_labels = kmeans.fit_predict(X)

with open("cluster_model.pkl", "wb") as f: 
    pickle.dump(kmeans, f)

print("Training Supervised model")
base_comprehension = X[:, 1] * 0.70
efficiency_bonus = np.where((X[:, 1] > 85) & (X[:, 0] < 2.5), (X[:, 1] - 85) * 1.5, 0.0)
effort_boost = (X[:, 0] / 6.0) * 25.0
y = np.clip(base_comprehension + effort_boost + efficiency_bonus + np.random.uniform(-3, 3, len(df)), 0.0, 100.0)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

predictor = LinearRegression()
predictor.fit(X_scaled, y)

with open("scaler.pkl", "wb") as f: pickle.dump(scaler, f)
with open("predictor.pkl", "wb") as f: pickle.dump(predictor, f)

print("Training Reinforcement Learning Model")
env = StudentEnv()
q_table = np.zeros((7, 11, env.action_space.n))
alpha, gamma, epsilon = 0.1, 0.95, 0.2

for episode in range(5000):
    state, _ = env.reset()
    h_idx = int(min(6, max(0, state[0])))
    m_idx = int(min(10, max(0, state[1] // 10)))
    
    for _ in range(30):
        action = env.action_space.sample() if np.random.uniform(0, 1) < epsilon else np.argmax(q_table[h_idx, m_idx])
        next_state, reward, _, _, _ = env.step(action)
        
        next_h = int(min(6, max(0, next_state[0])))
        next_m = int(min(10, max(0, next_state[1] // 10)))
        
        q_table[h_idx, m_idx, action] += alpha * (reward + gamma * np.max(q_table[next_h, next_m]) - q_table[h_idx, m_idx, action])
        h_idx, m_idx = next_h, next_m

with open("q_table.pkl", "wb") as f: 
    pickle.dump(q_table, f)
    
print("All model files compiled successfully.")