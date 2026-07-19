"""
FSP Benchmark Chart Generation Script
All charts for the GPU B&B for Flow Shop Scheduling presentation.
Data extracted from fsp_benchmark.log and fsp_benchmark_part2.log
Platform: TACC Lonestar6 — NVIDIA A100 + 128-core AMD EPYC 7763
"""
import plotly.graph_objects as go
import json, os
os.makedirs("charts", exist_ok=True)

# ── DATA ──────────────────────────────────────────────────────────────────────
data = {
    "20x20":  {"pools":[4096,8192,32768,131072,262144],
               "gpu":  [0.0025,0.0025,0.0034,0.0078,0.0151],
               "mt":   [0.0139,0.0155,0.0246,0.0486,0.0596],
               "st":   [0.0921,0.1854,0.7359,2.9498,5.8973]},
    "50x20":  {"pools":[4096,8192,32768,131072,262144],
               "gpu":  [0.0061,0.0062,0.0091,0.0201,0.0385],
               "mt":   [0.0022,0.0040,0.0141,0.0563,0.1108],
               "st":   [0.2072,0.4137,1.6543,6.6111,13.2393]},
    "100x20": {"pools":[4096,8192,32768,131072,262144],
               "gpu":  [0.0129,0.0129,0.0198,0.0500,0.0856],
               "mt":   [0.0037,0.0067,0.0258,0.1033,0.2039],
               "st":   [0.3824,0.7632,3.0773,12.2290,24.4514]},
    "200x20": {"pools":[4096,8192,32768,131072,262144],
               "gpu":  [0.0311,0.0312,0.0516,0.0941,0.1969],
               "mt":   [0.0071,0.0128,0.0528,0.3072,0.5803],
               "st":   [0.7336,1.4679,5.8692,23.4815,46.9450]},
}

# Thread scaling (Exp B — 200x20, pool=262,144)
threads   = [1, 2, 4, 8, 16, 32, 64, 128]
t_times   = [44.529, 22.2913, 11.1522, 5.5828, 2.9989, 1.5157, 0.7642, 0.5432]
t_speedup = [44.529/t for t in t_times]
t_ideal   = [float(t) for t in threads]

# GPU transfer breakdown (Exp C — 200x20, all pools)
pools_c = [4096, 8192, 32768, 131072, 262144]
h2d     = [0.99,  1.28,  2.84,  8.08,  11.30]
kernel  = [31.23, 31.22, 50.00, 99.71, 191.15]
d2h     = [0.10,  0.09,  0.16,  0.40,   0.59]

# Peak speedup per instance at pool=262,144
instances  = ["20x20", "50x20", "100x20", "200x20"]
gpu_spd_st = [391.41, 343.70, 285.51, 238.42]
mt_spd_st  = [98.96,  119.45, 119.90,  80.90]

TEAL, GOLD, GRAY = "#01696f", "#d19900", "#aaaaaa"

# ── CHART 1: Speedup by Instance Size ─────────────────────────────────────────
fig1 = go.Figure()
fig1.add_trace(go.Bar(x=instances, y=gpu_spd_st, name="GPU vs CPU-ST",
                      marker_color=TEAL, text=[f"{v:.0f}x" for v in gpu_spd_st],
                      textposition="outside"))
fig1.add_trace(go.Bar(x=instances, y=mt_spd_st, name="CPU-MT vs CPU-ST",
                      marker_color=GOLD, text=[f"{v:.0f}x" for v in mt_spd_st],
                      textposition="outside"))
fig1.update_layout(title="GPU Speedup Grows with Problem Size",
    barmode="group",
    legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5))
fig1.update_xaxes(title_text="Instance size")
fig1.update_yaxes(title_text="Speedup")
fig1.update_traces(cliponaxis=False)
fig1.write_image("charts/chart1_speedup_by_instance.png")
print("Chart 1 saved")

# ── CHART 2: Speedup vs Pool Size (200x20) ─────────────────────────────────────
d = data["200x20"]
gpu_spd = [s/g for s,g in zip(d["st"], d["gpu"])]
mt_spd  = [s/m for s,m in zip(d["st"], d["mt"])]
pool_labels = ["4,096","8,192","32,768","131,072","262,144"]

fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=pool_labels, y=gpu_spd, mode="lines+markers",
    name="GPU vs CPU-ST", line=dict(color=TEAL, width=3), marker=dict(size=10)))
fig2.add_trace(go.Scatter(x=pool_labels, y=mt_spd, mode="lines+markers",
    name="CPU-MT vs CPU-ST", line=dict(color=GOLD, width=3), marker=dict(size=10)))
fig2.update_layout(title="Speedup vs Pool Size (200x20 Instance)",
    legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5))
fig2.update_xaxes(title_text="Pool size (nodes)")
fig2.update_yaxes(title_text="Speedup")
fig2.write_image("charts/chart2_speedup_vs_pool_200x20.png")
print("Chart 2 saved")

# ── CHART 3: Thread Scaling ─────────────────────────────────────────────────────
xlabels = ["1","2","4","8","16","32","64","128"]
fig3 = go.Figure()
fig3.add_trace(go.Scatter(x=xlabels, y=t_ideal, mode="lines", name="Ideal (linear)",
    line=dict(color=GRAY, width=2, dash="dot")))
fig3.add_trace(go.Scatter(x=xlabels, y=t_speedup, mode="lines+markers",
    name="Actual speedup", line=dict(color=GOLD, width=3), marker=dict(size=10),
    fill="tonexty", fillcolor="rgba(209,153,0,0.08)"))
fig3.update_layout(title="CPU Thread Scaling (200x20, pool=262,144)",
    legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5))
fig3.update_xaxes(title_text="Thread count")
fig3.update_yaxes(title_text="Speedup")
fig3.write_image("charts/chart3_thread_scaling.png")
print("Chart 3 saved")

# ── CHART 4: GPU Transfer Breakdown ────────────────────────────────────────────
pool_c_labels = ["4k","8k","33k","131k","262k"]
fig4 = go.Figure()
fig4.add_trace(go.Bar(name="H2D Transfer", x=pool_c_labels, y=h2d,
    marker_color="#006494", text=[f"{v:.1f}" for v in h2d], textposition="inside"))
fig4.add_trace(go.Bar(name="GPU Kernel", x=pool_c_labels, y=kernel,
    marker_color=TEAL, text=[f"{v:.0f}" for v in kernel], textposition="inside"))
fig4.add_trace(go.Bar(name="D2H Transfer", x=pool_c_labels, y=d2h,
    marker_color="#7a39bb", text=[f"{v:.1f}" for v in d2h], textposition="inside"))
fig4.update_layout(barmode="stack", title="GPU Time: >92% Is Compute, Not Transfer",
    legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5))
fig4.update_xaxes(title_text="Pool size")
fig4.update_yaxes(title_text="Time (ms)")
fig4.write_image("charts/chart4_gpu_transfer_breakdown.png")
print("Chart 4 saved")

# ── CHART 5: GPU Eval Time vs Pool Size ────────────────────────────────────────
colors5 = [TEAL, "#006494", GOLD, "#a12c7b"]
pool_labels5 = ["4,096","8,192","32,768","131,072","262,144"]
fig5 = go.Figure()
for (inst, col) in zip(["20x20","50x20","100x20","200x20"], colors5):
    fig5.add_trace(go.Scatter(x=pool_labels5, y=data[inst]["gpu"],
        mode="lines+markers", name=inst,
        line=dict(color=col, width=2.5), marker=dict(size=8)))
fig5.update_layout(title="GPU Eval Time vs Pool Size (All Instances)",
    legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5))
fig5.update_xaxes(title_text="Pool size (nodes)")
fig5.update_yaxes(title_text="GPU time (s)")
fig5.write_image("charts/chart5_gpu_time_vs_pool.png")
print("Chart 5 saved")
print("All charts saved to ./charts/")
