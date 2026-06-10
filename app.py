import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_curve, auc
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Flood Risk Mapper", page_icon="🌊", layout="wide")
st.title("🌊 Flood Risk Mapper")
st.markdown("ML-based flood risk assessment using DEM-derived terrain features, rainfall, soil, and land cover inputs — mimicking a GEE/Sentinel workflow.")

with st.sidebar:
    st.header("Study Area")
    grid_size  = st.slider("Grid Size (cells per side)", 20, 80, 40)
    seed       = st.number_input("Random Seed", value=42)
    st.header("Rainfall Event")
    rainfall   = st.slider("Rainfall Intensity (mm/hr)", 10, 200, 80)
    duration   = st.slider("Duration (hours)", 1, 72, 24)
    antecedent = st.slider("Antecedent Moisture (0–1)", 0.0, 1.0, 0.5, 0.05)
    st.header("Model")
    n_est  = st.slider("GB Estimators", 50, 500, 200, 50)
    lr     = st.slider("Learning Rate", 0.01, 0.3, 0.1, 0.01)
    test_p = st.slider("Test Split %", 10, 30, 20)

np.random.seed(int(seed))
G = int(grid_size)
N = G * G

# ── Simulate DEM and terrain features ────────────────────────────────────────
x = np.linspace(0, 1, G)
y = np.linspace(0, 1, G)
xx, yy = np.meshgrid(x, y)

elevation = (
    30 * np.sin(3 * np.pi * xx) * np.cos(2 * np.pi * yy)
    + 20 * np.random.randn(G, G)
    + 50
).clip(0, 200)

slope = np.sqrt(np.gradient(elevation, axis=0)**2 + np.gradient(elevation, axis=1)**2)

flow_acc  = np.random.exponential(50, (G, G))
flow_acc += (1 - elevation / elevation.max()) * 100

twi = np.log((flow_acc + 1) / (slope + 0.01))

soil_perm = np.random.choice([0.2, 0.5, 0.8], size=(G, G),
                              p=[0.3, 0.4, 0.3])
land_cover = np.random.choice([0, 1, 2, 3], size=(G, G),
                               p=[0.3, 0.25, 0.25, 0.2])
imperv = np.where(land_cover == 0, 0.8,
         np.where(land_cover == 1, 0.3,
         np.where(land_cover == 2, 0.1, 0.05)))

distance_to_river = np.sqrt((xx - 0.5)**2 + (yy - 0.3)**2)

rainfall_total = rainfall * duration
runoff = rainfall_total * imperv * (1 + antecedent) * (flow_acc / flow_acc.max())

# ── Synthetic flood label ─────────────────────────────────────────────────────
flood_score = (
    0.3 * (1 - elevation / elevation.max())
    + 0.25 * (twi / twi.max())
    + 0.2 * (runoff / runoff.max())
    + 0.15 * (1 - distance_to_river / distance_to_river.max())
    + 0.1 * (1 - soil_perm)
    + 0.05 * imperv
)
threshold = np.percentile(flood_score, 70)
flooded   = (flood_score > threshold).astype(int)

features = pd.DataFrame({
    "elevation":        elevation.flatten(),
    "slope":            slope.flatten(),
    "flow_accumulation":flow_acc.flatten(),
    "TWI":              twi.flatten(),
    "soil_permeability":soil_perm.flatten(),
    "impervious_pct":   imperv.flatten(),
    "dist_to_river":    distance_to_river.flatten(),
    "rainfall_runoff":  runoff.flatten(),
    "antecedent_moist": np.full(N, antecedent),
    "land_cover":       land_cover.flatten().astype(float),
})
labels = flooded.flatten()

X_tr, X_te, y_tr, y_te = train_test_split(features.values, labels,
                                            test_size=test_p/100,
                                            random_state=int(seed), stratify=labels)
scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_te_s = scaler.transform(X_te)

gb = GradientBoostingClassifier(n_estimators=n_est, learning_rate=lr,
                                 max_depth=4, random_state=int(seed))
gb.fit(X_tr_s, y_tr)
y_pred  = gb.predict(X_te_s)
y_prob  = gb.predict_proba(X_te_s)[:, 1]
acc     = (y_pred == y_te).mean() * 100
fpr, tpr, _ = roc_curve(y_te, y_prob)
roc_auc = auc(fpr, tpr)

risk_prob = gb.predict_proba(scaler.transform(features.values))[:, 1]
risk_map  = risk_prob.reshape(G, G)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Model Accuracy",  f"{acc:.1f}%")
c2.metric("ROC-AUC",         f"{roc_auc:.3f}")
c3.metric("Flooded Cells",   f"{labels.sum():,} / {N:,}")
c4.metric("Flood Area %",    f"{labels.mean()*100:.1f}%")

tab1, tab2, tab3, tab4 = st.tabs(["🗺️ Risk Map", "📈 ROC & Performance",
                                    "🔥 Feature Importance", "🌧️ Scenario"])

with tab1:
    fig = make_subplots(rows=1, cols=3,
                        subplot_titles=("Elevation (m)", "TWI", "Flood Risk Probability"))
    fig.add_trace(go.Heatmap(z=elevation, colorscale="Earth", showscale=True,
                             colorbar=dict(title="m", x=0.3)), 1, 1)
    fig.add_trace(go.Heatmap(z=twi, colorscale="Blues", showscale=True,
                             colorbar=dict(title="TWI", x=0.65)), 1, 2)
    fig.add_trace(go.Heatmap(z=risk_map, colorscale="RdYlGn_r", zmin=0, zmax=1,
                             showscale=True, colorbar=dict(title="Risk", x=1.0)), 1, 3)
    fig.update_layout(template="plotly_dark", height=400)
    st.plotly_chart(fig, use_container_width=True)

    risk_classes = pd.cut(risk_prob,
                          bins=[0, 0.25, 0.5, 0.75, 1.0],
                          labels=["Low","Moderate","High","Very High"])
    rc = risk_classes.value_counts().sort_index()
    fig2 = go.Figure(go.Bar(x=rc.index, y=rc.values,
                             marker_color=["#4CAF50","#FFB74D","#FF5722","#F44336"]))
    fig2.update_layout(template="plotly_dark", height=300,
                       title="Risk Class Distribution", yaxis_title="Cell Count")
    st.plotly_chart(fig2, use_container_width=True)

with tab2:
    fig3 = make_subplots(rows=1, cols=2,
                         subplot_titles=("ROC Curve", "Precision-Recall by Threshold"))
    fig3.add_trace(go.Scatter(x=fpr, y=tpr, name=f"AUC={roc_auc:.3f}",
                              line=dict(color="#4FC3F7", width=2)), 1, 1)
    fig3.add_trace(go.Scatter(x=[0,1], y=[0,1], name="Random",
                              line=dict(color="gray", dash="dash")), 1, 1)
    report = classification_report(y_te, y_pred, output_dict=True)
    cats   = ["0 (No Flood)", "1 (Flood)"]
    prec   = [report["0"]["precision"], report["1"]["precision"]]
    rec    = [report["0"]["recall"],    report["1"]["recall"]]
    fig3.add_trace(go.Bar(x=cats, y=prec, name="Precision",
                          marker_color="#81C784"), 1, 2)
    fig3.add_trace(go.Bar(x=cats, y=rec,  name="Recall",
                          marker_color="#FFB74D"), 1, 2)
    fig3.update_layout(template="plotly_dark", height=400, barmode="group")
    st.plotly_chart(fig3, use_container_width=True)

with tab3:
    fi = pd.Series(gb.feature_importances_, index=features.columns).sort_values(ascending=True)
    fig4 = go.Figure(go.Bar(x=fi.values, y=fi.index, orientation="h",
                             marker_color="#4FC3F7"))
    fig4.update_layout(template="plotly_dark", height=420,
                       title="Feature Importances (Gradient Boosting)",
                       xaxis_title="Importance")
    st.plotly_chart(fig4, use_container_width=True)

with tab4:
    st.markdown("Adjust rainfall to see how the flood risk map changes.")
    new_rain = st.slider("New Rainfall (mm/hr)", 10, 300, int(rainfall))
    new_dur  = st.slider("New Duration (hrs)",   1, 72,  int(duration))
    new_runoff = new_rain * new_dur * imperv * (1 + antecedent) * (flow_acc / flow_acc.max())
    feat2 = features.copy()
    feat2["rainfall_runoff"] = new_runoff.flatten()
    new_risk = gb.predict_proba(scaler.transform(feat2.values))[:, 1].reshape(G, G)
    fig5 = make_subplots(rows=1, cols=2,
                         subplot_titles=(f"Original ({rainfall}mm/hr × {duration}h)",
                                          f"Scenario ({new_rain}mm/hr × {new_dur}h)"))
    fig5.add_trace(go.Heatmap(z=risk_map, colorscale="RdYlGn_r", zmin=0, zmax=1,
                              showscale=False), 1, 1)
    fig5.add_trace(go.Heatmap(z=new_risk, colorscale="RdYlGn_r", zmin=0, zmax=1,
                              showscale=True, colorbar=dict(title="Risk")), 1, 2)
    fig5.update_layout(template="plotly_dark", height=400)
    st.plotly_chart(fig5, use_container_width=True)
    delta_flood = (new_risk > 0.5).mean() - (risk_map > 0.5).mean()
    st.metric("Change in High-Risk Area", f"{delta_flood*100:+.1f}%",
              delta_color="inverse")