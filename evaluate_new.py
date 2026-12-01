#!/usr/bin/env python3
"""
ACOPF Multi-Seed Model Evaluation Script
Generates aggregated metrics (Mean ± Std across seeds) for DC3-style comparison tables 
and rigorous pooled performance plots across 5 architectures x 5 runs each.
"""
import os
# Prevent OpenMP runtime crash on Windows Conda environments
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import time
import sys
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import seaborn as sns
import argparse
from scipy import stats
from statsmodels.stats.multitest import multipletests
from itertools import combinations

# 1. IMPORT YOUR MODEL CLASSES HERE
# (Ensure whatever class KKT uses is imported here if different from baselineQCQPMLP)
from ACOPF_pinn_baseline import baselineQCQPMLP
from ACOPF_pinn_rahul import RahulSinglePINN_Smax
from ACOPF_Hard_KKT import HardKKT_QCQPMLP
from ACOPF_ablation import AblatedQCQPMLP

# --- CORE EVALUATION FUNCTION ---
def evaluate_model(model: nn.Module, model_name: str, test_loader: DataLoader, problem: dict, device: torch.device):
    model.eval()
    
    total_samples = 0
    total_time = 0.0
    
    all_objs = []
    all_max_eq, all_mean_eq = [], []
    all_max_ineq, all_mean_ineq = [], []
    all_mae_v, all_mae_pg, all_mae_qg = [], [], []

    instance_rows = []
    instance_counter = 0
    
    # Pre-extract bounds to avoid redundant batch expansions
    smax = problem["smax"].unsqueeze(0)
    angmax = problem["angmax"].unsqueeze(0)
    angmin = problem["angmin"].unsqueeze(0)
    Vmin = problem["Vmin"].unsqueeze(0)
    Vmax = problem["Vmax"].unsqueeze(0)
    pmax = problem["pmax"].unsqueeze(0)
    pmin = problem["pmin"].unsqueeze(0)
    qmax = problem["qmax"].unsqueeze(0)
    qmin = problem["qmin"].unsqueeze(0)
    c2, c1, c0 = problem["c2"].unsqueeze(0), problem["c1"].unsqueeze(0), problem["c0"].unsqueeze(0)
    
    # Pre-extract Grid Graph Topology Tensors
    nbus = problem["nbus"]
    fbus = problem["fbus"]
    tbus = problem["tbus"]
    
    g11, g12 = problem["g11"].unsqueeze(0), problem["g12"].unsqueeze(0)
    g21, g22 = problem["g21"].unsqueeze(0), problem["g22"].unsqueeze(0)
    b11, b12 = problem["b11"].unsqueeze(0), problem["b12"].unsqueeze(0)
    b21, b22 = problem["b21"].unsqueeze(0), problem["b22"].unsqueeze(0)
    
    Gs, Bs = problem["Gs"].unsqueeze(0), problem["Bs"].unsqueeze(0)
    
    plot_data = {
        "ipopt_costs": [], 
        "nn_costs": [], 
        "max_violations": []
    }

    with torch.no_grad():
        for Pd_batch, Qd_batch, v_gt, pg_gt, qg_gt in test_loader:
            Pd_batch, Qd_batch = Pd_batch.float(), Qd_batch.float()
            v_gt, pg_gt, qg_gt = v_gt.float(), pg_gt.float(), qg_gt.float()
            
            B = Pd_batch.shape[0]
            total_samples += B
            
            # --- Timing Inference ---
            start_time = time.perf_counter()
            
            # Handle different forward signatures and return lengths
            if "Rahul" in model_name:
                outputs = model(Pd_batch, Qd_batch, problem)
            else:
                outputs = model(Pd_batch, Qd_batch, problem)
                
            # Safely extract the 3 primal variables (v, pg, qg) whether the model 
            # returns just 3 items or 15 items (like Hard KKT duals)
            v, pg, qg = outputs[0], outputs[1], outputs[2]
            
            total_time += (time.perf_counter() - start_time)

            # Distance from Ground Truth (MAE)
            all_mae_v.append(torch.abs(v - v_gt).mean().item())
            all_mae_pg.append(torch.abs(pg - pg_gt).mean().item())
            all_mae_qg.append(torch.abs(qg - qg_gt).mean().item())

            # --- Objective Value Error vs IPOPT (%) ---
            cost_nn = c2.expand(B,-1) * (pg ** 2) + c1.expand(B,-1) * pg + c0.expand(B,-1)
            cost_ipopt = c2.expand(B,-1) * (pg_gt ** 2) + c1.expand(B,-1) * pg_gt + c0.expand(B,-1)
            
            obj_nn = cost_nn.sum(dim=1)
            obj_ipopt = cost_ipopt.sum(dim=1)
            
            # Calculate Signed Relative Percentage Error (Optimality Gap)
            obj_gap_pct = ((obj_nn - obj_ipopt) / obj_ipopt) * 100.0
            
            # Store signed gap
            all_objs.extend(obj_gap_pct.cpu().numpy())
            plot_data["nn_costs"].extend(obj_nn.cpu().numpy())
            plot_data["ipopt_costs"].extend(obj_ipopt.cpu().numpy())

            # --- Evaluate Physics using Sparse Graph Constraints ---
            vr = v[:, :nbus]
            vi = v[:, nbus:]
            vv = vr**2 + vi**2  # Nodal voltage squared [B, nbus]
            
            # Slice voltages to branch from/to endpoints
            vr_f, vi_f = vr[:, fbus], vi[:, fbus]
            vr_t, vi_t = vr[:, tbus], vi[:, tbus]
            
            vv_f = vr_f**2 + vi_f**2
            vv_t = vr_t**2 + vi_t**2
            
            # EXACT MATCH WITH TRAINING SCRIPTS
            v_rt_cross = vr_f * vr_t + vi_f * vi_t
            v_it_cross = vr_f * vi_t - vi_f * vr_t
            
            # Branch Active & Reactive Power Flows (Corrected)
            pf = g11 * vv_f - (g12 - b21) * v_rt_cross + (g21 + b12) * v_it_cross
            qf = -b11 * vv_f + (b12 + g21) * v_rt_cross + (b21 - g12) * v_it_cross
            pt = g22 * vv_t - (g12 + b21) * v_rt_cross + (g21 - b12) * v_it_cross
            qt = -b22 * vv_t + (b12 - g21) * v_rt_cross - (b21 + g12) * v_it_cross
            
            # Nodal Power Injections (Starts with Shunt Consumption)
            vp = Gs.expand(B, -1) * vv
            vq = -Bs.expand(B, -1) * vv
            
            # Aggregate Branch Flows into Nodes using scatter_add
            fbus_exp = fbus.unsqueeze(0).expand(B, -1)
            tbus_exp = tbus.unsqueeze(0).expand(B, -1)
            
            vp.scatter_add_(1, fbus_exp, pf)
            vp.scatter_add_(1, tbus_exp, pt)
            
            vq.scatter_add_(1, fbus_exp, qf)
            vq.scatter_add_(1, tbus_exp, qt)

            # --- Equality Constraints (Power Balance) ---
            h_p = (pg @ problem["C_g"].T) - Pd_batch - vp
            h_q = (qg @ problem["C_g"].T) - Qd_batch - vq
            
            eq_violations = torch.cat([h_p.abs(), h_q.abs()], dim=1)
            batch_max_eq = eq_violations.max(dim=1).values
            batch_mean_eq = eq_violations.mean(dim=1)

            # --- Inequality Constraints (Corrected Angle Bounds) ---
            g_sf = (pf**2 + qf**2) - smax.expand(B,-1)**2
            g_st = (pt**2 + qt**2) - smax.expand(B,-1)**2
            g_pg_max = pg - pmax.expand(B,-1)
            g_pg_min = pmin.expand(B,-1) - pg
            g_qg_max = qg - qmax.expand(B,-1)
            g_qg_min = qmin.expand(B,-1) - qg
            
            g_ang_min = torch.tan(angmin.expand(B,-1)) * v_rt_cross - v_it_cross
            g_ang_max = v_it_cross - torch.tan(angmax.expand(B,-1)) * v_rt_cross
            
            g_v_max = vv - (Vmax.expand(B,-1)**2)
            g_v_min = (Vmin.expand(B,-1)**2) - vv

            ineq_violations = torch.cat([
                F.relu(g_sf), F.relu(g_st), 
                F.relu(g_pg_max), F.relu(g_pg_min), F.relu(g_qg_max), F.relu(g_qg_min),
                F.relu(g_ang_min), F.relu(g_ang_max), 
                F.relu(g_v_max), F.relu(g_v_min)
            ], dim=1)
            
            batch_max_ineq = ineq_violations.max(dim=1).values
            batch_mean_ineq = ineq_violations.mean(dim=1)

            for j in range(B):
                instance_rows.append({
                    "Instance_ID": instance_counter + j,
                    "Optimality_Gap": obj_gap_pct[j].item(),
                    "Max_Eq": batch_max_eq[j].item(),
                    "Mean_Eq": batch_mean_eq[j].item(),
                    "Max_Ineq": batch_max_ineq[j].item(),
                    "Mean_Ineq": batch_mean_ineq[j].item(),
                })

            instance_counter += B
            
            # Absolute worst violation per sample for plotting
            batch_max_eq = eq_violations.max(dim=1).values
            batch_max_ineq = ineq_violations.max(dim=1).values
            batch_max_viol = torch.max(batch_max_eq, batch_max_ineq)
            plot_data["max_violations"].extend(batch_max_viol.cpu().numpy())

    # Return raw numerical means for aggregation across seeds
    df_inst = pd.DataFrame(instance_rows)

    raw_metrics = {
        "Obj_Mean": df_inst["Optimality_Gap"].mean(),
        "Max_Eq": df_inst["Max_Eq"].mean(),
        "Mean_Eq": df_inst["Mean_Eq"].mean(),
        "Max_Ineq": df_inst["Max_Ineq"].mean(),
        "Mean_Ineq": df_inst["Mean_Ineq"].mean(),
        "MAE_v": np.mean(all_mae_v),
        "MAE_pg": np.mean(all_mae_pg),
        "MAE_qg": np.mean(all_mae_qg),
        "Time_s": total_time / total_samples,
    }
    
    plot_data["nn_costs"] = np.array(plot_data["nn_costs"])
    plot_data["ipopt_costs"] = np.array(plot_data["ipopt_costs"])
    plot_data["max_violations"] = np.array(plot_data["max_violations"])
    
    return raw_metrics, plot_data, pd.DataFrame(instance_rows)

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # === Setup Command Line Arguments ===
    parser = argparse.ArgumentParser(description="Evaluate Architectures.")
    parser.add_argument('--case_name', type=str, required=True, help="Name of the grid case (e.g., pglib_opf_case3_lmbd)")
    parser.add_argument('--bus_number', type=int, required=True, help="Number of buses in the grid case")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on device: {device}")

    # =========================================================================
    # SYSTEM CONFIGURATION
    # =========================================================================
    bus_number = args.bus_number  # <--- ONLY CHANGE THIS NUMBER (e.g., 14, 57, 162, 300)
    # Note: Adjust the string format below if case 162 has a different suffix like '_ieee_dtc'
    case_name = args.case_name  # <--- ONLY CHANGE THIS STRING (e.g., pglib_opf_case3_lmbd, pglib_opf_case14_ieee, etc.)
    total_samples = 10000
    model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", str(bus_number))
    
    print(f"Targeting Dataset: {case_name}")
    print(f"Looking for models in: {model_dir}")
    # =========================================================================

    # 1. Load Data
    dataset_path = f'./dataset/{case_name}_{total_samples}.pt'
    try:
        problem = torch.load(dataset_path, map_location=device)
    except FileNotFoundError:
        print(f"CRITICAL: Dataset not found at {dataset_path}")
        sys.exit(1)

    # 2. Extract EXACTLY the Test Set (The remaining 10%)
    actual_total_samples = problem["Pd_all"].shape[0] 
    train_size = int(0.8 * actual_total_samples)
    val_size = int(0.1 * actual_total_samples)
    test_start = train_size + val_size

    test_Pd = problem["Pd_all"][test_start:].to(device, dtype=torch.float32)
    test_Qd = problem["Qd_all"][test_start:].to(device, dtype=torch.float32)

    # Load IPOPT Ground Truth for the Test Set
    gt_path = f'./result/ipopt_baseline_{case_name}_{actual_total_samples - test_start}_instances.npz'
    try:
        gt_data = np.load(gt_path)
    except FileNotFoundError:
        print(f"CRITICAL: Ground truth file not found at {gt_path}. Required for gap plotting.")
        sys.exit(1)

    status = gt_data['status']
    mask = np.array(['ok' in s.lower() or 'optimal' in s.lower() for s in status])
    print(f"Total Test Instances: {len(mask)} | Successful IPOPT Solves: {mask.sum()}")

    test_v_gt = torch.tensor(gt_data['v_optimal'][mask], dtype=torch.float32).to(device)
    test_pg_gt = torch.tensor(gt_data['pg_optimal'][mask], dtype=torch.float32).to(device)
    test_qg_gt = torch.tensor(gt_data['qg_optimal'][mask], dtype=torch.float32).to(device)
    
    test_Pd = test_Pd[mask]
    test_Qd = test_Qd[mask]

    assert test_Pd.shape[0] == test_v_gt.shape[0], "Dataset size mismatch between PINN test set and IPOPT baseline!"

    for key, value in problem.items():
        if isinstance(value, torch.Tensor):
            if value.is_floating_point():
                problem[key] = value.to(device, dtype=torch.float32)
            else:
                problem[key] = value.to(device)

    batch_size = 1024 
    test_dataset = TensorDataset(test_Pd, test_Qd, test_v_gt, test_pg_gt, test_qg_gt)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    slack_imag_idx = (problem["a_ref"] == 1).nonzero(as_tuple=True)[0].item()
    nbus = problem["nbus"]
    ngen = problem["ngen"]
    nbranch = problem["nbranch"]

    # 3. Dynamic Multi-Seed Model Registry
    def get_model_paths(arch_keyword):
        """Helper to find all matching model runs alphabetically (by timestamp)"""
        search_pattern = os.path.join(model_dir, f"*{arch_keyword}*.pth")
        paths = sorted(glob.glob(search_pattern))
        if not paths:
            print(f" ⚠️ WARNING: No checkpoints found matching '{arch_keyword}' in {model_dir}")
        return paths

    architectures_config = {
        "PINN Baseline": {
            "class": lambda: baselineQCQPMLP(nbus, ngen, slack_imag_idx).to(device),
            "paths": get_model_paths("pinn_model")
        },
        "DC3": {
            "class": lambda: baselineQCQPMLP(nbus, ngen, slack_imag_idx).to(device),
            "paths": get_model_paths("dc3_model")
        },
        "FSNet": {
            "class": lambda: baselineQCQPMLP(nbus, ngen, slack_imag_idx).to(device),
            "paths": get_model_paths("fsnet_model")
        },
        "KKT": {
            "class": lambda: HardKKT_QCQPMLP(nbus, ngen, nbranch, slack_imag_idx).to(device),
            "paths": get_model_paths("hardkkt")
        },
        "Rahul's Model": {
            "class": lambda: RahulSinglePINN_Smax(nbus, ngen, nbranch).to(device),
            "paths": get_model_paths("rahul_model")
        },
        "Ablated PINN": {
            "class": lambda: AblatedQCQPMLP(nbus, ngen, slack_imag_idx).to(device),
            "paths": get_model_paths("ablation_model") 
        }
    }

    # 4. Evaluation Loop
    raw_results_list = []
    # Structure: arch_plot_artifacts[arch_name] = [plot_data_run1, plot_data_run2, ...]
    arch_plot_artifacts = {arch: [] for arch in architectures_config.keys()}
    all_instance_results = []

    for arch_name, config in architectures_config.items():
        print(f"\n--- Evaluating Architecture: {arch_name} ---")
        
        if not config["paths"]:
            print(f"  [Skipped] No checkpoints available.")
            continue
            
        for run_idx, path in enumerate(config["paths"]):
            model = config["class"]()
            try:
                # Inside evaluate_new.py around line 300:
                state_dict = torch.load(path, map_location=device, weights_only=True)
                # Strip '_orig_mod.' prefix added by torch.compile
                new_state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
                model.load_state_dict(new_state_dict)
                model = model.to(device).float() 
                
                raw_metrics, plot_data, df_instances = evaluate_model(model, arch_name, test_loader, problem, device)
                df_instances["Architecture"] = arch_name
                df_instances["Run"] = run_idx + 1
                all_instance_results.append(df_instances)
                
                # Store identifying metadata
                raw_metrics["Architecture"] = arch_name
                raw_metrics["Run"] = f"Run {run_idx + 1}"
                raw_results_list.append(raw_metrics)
                
                arch_plot_artifacts[arch_name].append(plot_data)
                print(f"  [Run {run_idx+1}] Evaluated successfully | Obj: {raw_metrics['Obj_Mean']:.2f} | Max Viol: {raw_metrics['Max_Ineq']:.4f}")
                
            except Exception as e:
                print(f"  [Run {run_idx+1}] Failed due to error: {e}")
    df_instances_all = pd.concat(all_instance_results, ignore_index=True)

    df_instances_all.to_csv(
        f"result/hierarchical_raw_case{bus_number}.csv",
        index=False
    )
    # =========================================================================
    # METRICS AGGREGATION & REPORTING
    # =========================================================================
    df_raw = pd.DataFrame(raw_results_list)
    
    if not df_raw.empty:
        print("\n=========================================================================================")
        print("TABLE 1: INDIVIDUAL CHECKPOINT EVALUATIONS (ALL IDENTIFIED RUNS)")
        print("=========================================================================================")
        df_display_raw = df_raw.copy()
        df_display_raw["Obj. Error (%)"] = df_display_raw.apply(lambda r: f"{r['Obj_Mean']:.2f}", axis=1)
        df_display_raw = df_display_raw[["Architecture", "Run", "Obj. Error (%)", "Max_Eq", "Mean_Eq", "Max_Ineq", "Mean_Ineq", "MAE_v", "MAE_pg", "MAE_qg", "Time_s"]]
        print(df_display_raw.to_string(index=False))
        # Save the DataFrame directly to an Excel file named after the bus_number
        df_display_raw.to_excel(f"{bus_number}.xlsx", index=False)
        
        print("\n=========================================================================================")
        print("TABLE 2: PAPER-READY COMPARISON TABLE (AGGREGATED MEAN ± STD ACROSS SEEDS)")
        print("=========================================================================================")

        def ci95(values):
            values = np.asarray(values, dtype=float)
            n = len(values)
            mean = np.mean(values)
            sd = np.std(values, ddof=1)
            se = sd / np.sqrt(n)
            tcrit = stats.t.ppf(0.975, df=n - 1)

            return mean - tcrit * se, mean + tcrit * se
        
        summary_rows = []
        for arch_name, group in df_raw.groupby("Architecture", sort=False):
            n_seeds = len(group)
            mean_gap = group['Obj_Mean'].mean()
            std_gap = group['Obj_Mean'].std()
            
            # Format explicitly with sign (+/-) so reviewers see cost undercutting
            gap_lo, gap_hi = ci95(group["Obj_Mean"])
            maxeq_lo, maxeq_hi = ci95(group["Max_Eq"])
            meaneq_lo, meaneq_hi = ci95(group["Mean_Eq"])
            maxineq_lo, maxineq_hi = ci95(group["Max_Ineq"])
            meanineq_lo, meanineq_hi = ci95(group["Mean_Ineq"])
            
            summary_rows.append({
                "Architecture": f"{arch_name} (n={n_seeds})",
                "Optimality Gap (%)": (
                    f"{mean_gap:+.2f} ± {std_gap:.2f} "
                    f"[{gap_lo:.2f}, {gap_hi:.2f}]"
                ),
                "Max Eq. (p.u.)": (
                        f"{group['Max_Eq'].mean():.2f} ± {group['Max_Eq'].std():.2f} "
                        f"[{maxeq_lo:.2f}, {maxeq_hi:.2f}]"
                    ),
                "Mean Eq. (p.u.)": (
                        f"{group['Mean_Eq'].mean():.2f} ± {group['Mean_Eq'].std():.2f} "
                        f"[{meaneq_lo:.2f}, {meaneq_hi:.2f}]"
                    ),
                #f"{group['Mean_Eq'].mean():.2f} ± {group['Mean_Eq'].std():.2f}",
                "Max Ineq. (p.u.)": (
                        f"{group['Max_Ineq'].mean():.2f} ± {group['Max_Ineq'].std():.2f} "
                        f"[{maxineq_lo:.2f}, {maxineq_hi:.2f}]"
                    ),
                #f"{group['Max_Ineq'].mean():.2f} ± {group['Max_Ineq'].std():.2f}",
                "Mean Ineq. (p.u.)": (
                        f"{group['Mean_Ineq'].mean():.2f} ± {group['Mean_Ineq'].std():.2f} "
                        f"[{meanineq_lo:.2f}, {meanineq_hi:.2f}]"
                    ),
                #f"{group['Mean_Ineq'].mean():.4f} ± {group['Mean_Ineq'].std():.4f}",
                "MAE v": f"{group['MAE_v'].mean():.5f}",
                "MAE pg": f"{group['MAE_pg'].mean():.4f}",
                "MAE qg": f"{group['MAE_qg'].mean():.4f}",
                "Time (s)": f"{group['Time_s'].mean():.6f} ± {group['Time_s'].std():.6f}"
            })
            
        df_summary = pd.DataFrame(summary_rows)
        try:
            from IPython.display import display
            print(df_summary.to_string(index=False))
        except ImportError:
            print(df_summary.to_string(index=False))
            
        os.makedirs("plot", exist_ok=True)
        df_summary.to_csv(f"plot/paper_comparison_table_case{bus_number}.csv", index=False)
    else:
        print("WARNING: No models were successfully evaluated.")
        sys.exit(0)

    # =========================================================================
    # RUN-LEVEL STATISTICAL ANALYSIS
    # =========================================================================

    metrics = [
        "Optimality_Gap",
        "Max_Eq",
        "Mean_Eq",
        "Max_Ineq",
        "Mean_Ineq"
    ]

    # Collapse the 1,000 test instances within each trained model.
    # Result: ONE value per architecture per independent training run.
    df_run_level = (
        df_instances_all
        .groupby(["Architecture", "Run"], as_index=False)[metrics]
        .mean()
    )

    print("\nRUN-LEVEL DATA USED FOR STATISTICAL TESTING")
    print(df_run_level.to_string(index=False))

    df_run_level.to_csv(
        f"result/run_level_case{bus_number}.csv",
        index=False
    )

    pairwise_results = []

    architectures = df_run_level["Architecture"].unique()

    for metric in metrics:
        for arch_a, arch_b in combinations(architectures, 2):

            x = df_run_level.loc[
                df_run_level["Architecture"] == arch_a, metric
            ].values

            y = df_run_level.loc[
                df_run_level["Architecture"] == arch_b, metric
            ].values

            result = stats.permutation_test(
                (x, y),
                statistic=lambda a, b: np.mean(a) - np.mean(b),
                permutation_type="independent",
                alternative="two-sided",
                n_resamples=10000,
                random_state=42
            )

            pairwise_results.append({
                "Metric": metric,
                "Architecture_A": arch_a,
                "Architecture_B": arch_b,
                "Mean_A": np.mean(x),
                "Mean_B": np.mean(y),
                "Difference": np.mean(x) - np.mean(y),
                "p_value": result.pvalue
            })

    df_pairwise = pd.DataFrame(pairwise_results)

    # Multiple-comparison correction
    df_pairwise["p_adjusted"] = np.nan
    df_pairwise["Significant"] = False

    for metric in metrics:
        mask_metric = df_pairwise["Metric"] == metric

        reject, p_adjusted, _, _ = multipletests(
            df_pairwise.loc[mask_metric, "p_value"],
            alpha=0.05,
            method="holm"
        )

        df_pairwise.loc[mask_metric, "p_adjusted"] = p_adjusted
        df_pairwise.loc[mask_metric, "Significant"] = reject

    df_pairwise.to_csv(
        f"result/pairwise_runlevel_case{bus_number}.csv",
        index=False
    )

    print("\nRUN-LEVEL PAIRWISE STATISTICAL TESTS")
    print(df_pairwise.to_string(index=False))

    # =========================================================================
    # HIERARCHICAL BOOTSTRAP
    # =========================================================================

    def hierarchical_bootstrap(df, metric, n_boot=10000, seed=42):
        """
        Bootstrap hierarchy:
            training runs -> test instances within each sampled run
        """
        rng = np.random.default_rng(seed)

        runs = df["Run"].unique()
        boot_stats = np.empty(n_boot)

        for b in range(n_boot):

            # Level 1: resample the 5 training runs
            sampled_runs = rng.choice(runs, size=len(runs), replace=True)

            run_means = []

            for run in sampled_runs:
                values = df.loc[df["Run"] == run, metric].to_numpy()

                # Level 2: resample test instances within this run
                sampled_values = rng.choice(
                    values,
                    size=len(values),
                    replace=True
                )

                run_means.append(sampled_values.mean())

            boot_stats[b] = np.mean(run_means)

        return (
            np.mean(boot_stats),
            np.percentile(boot_stats, 2.5),
            np.percentile(boot_stats, 97.5)
        )

    bootstrap_rows = []
    for arch_name in df_instances_all["Architecture"].unique():

        df_arch = df_instances_all[
            df_instances_all["Architecture"] == arch_name
        ]

        for metric in metrics:

            boot_mean, ci_low, ci_high = hierarchical_bootstrap(
                df_arch,
                metric,
                n_boot=1000,
                seed=42
            )

            bootstrap_rows.append({
                "Architecture": arch_name,
                "Metric": metric,
                "Bootstrap_Mean": boot_mean,
                "CI95_Low": ci_low,
                "CI95_High": ci_high
            })

    df_bootstrap = pd.DataFrame(bootstrap_rows)

    df_bootstrap.to_csv(
        f"result/hierarchical_bootstrap_case{bus_number}.csv",
        index=False
    )

    print("\nHIERARCHICAL BOOTSTRAP 95% CONFIDENCE INTERVALS")
    print(df_bootstrap.to_string(index=False))

    # =========================================================================
    # PLOTTING SECTION
    # =========================================================================
    print("\nGenerating rigorous validation plots across all seeds...")
    os.makedirs("plot", exist_ok=True)

    # -------------------------------------------------------------
    # PLOT 1: Sorted Error Curves (2x3 Grid to fit 5 Architectures)
    # -------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    axes = axes.flatten()

    for i, (arch_name, runs_data) in enumerate(arch_plot_artifacts.items()):
        ax = axes[i]
        if runs_data:
            all_sorted_viols = []
            
            for r_idx, run_artifact in enumerate(runs_data):
                viols = run_artifact["max_violations"]
                sorted_viols = np.sort(viols)
                all_sorted_viols.append(sorted_viols)
                
                ax.plot(range(len(sorted_viols)), sorted_viols, alpha=0.25, color='red', 
                        linewidth=1, label='Individual Runs' if r_idx == 0 else "")
            
            min_len = min(len(v) for v in all_sorted_viols)
            stacked_viols = np.vstack([v[:min_len] for v in all_sorted_viols])
            median_curve = np.median(stacked_viols, axis=0)
            
            ax.plot(range(min_len), median_curve, color='darkred', linewidth=2.5, label='Median across seeds')
            
            ax.set_yscale('log')
            ax.axhline(y=1e-4, color='k', linestyle='--', linewidth=1.5, label='Tolerance (1e-4)')
            
            ax.set_title(f"{arch_name} ({len(runs_data)} seeds)", fontsize=12, fontweight='bold')
            ax.set_xlabel("Sample Index (Sorted by Error)")
            ax.set_ylabel("Max Violation (p.u.) [Log Scale]")
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.legend(loc='upper left', fontsize=9)
        else:
            ax.set_title(f"{arch_name} (No Data)")
            ax.axis('off')

    axes[5].axis('off')

    plt.tight_layout()
    plt.savefig(f"plot/sorted_error_curves_multiseed_case{bus_number}.pdf", format="pdf", bbox_inches="tight")

    # -------------------------------------------------------------
    # PLOT 2: Pooled Distribution of Maximum Violations
    # -------------------------------------------------------------
    plot_rows = []
    for arch_name, runs_data in arch_plot_artifacts.items():
        if runs_data:
            # Loop through each run separately to keep track of the Run ID
            for run_idx, run_artifact in enumerate(runs_data):
                viols = run_artifact["max_violations"]
                viols_safe = np.clip(viols, a_min=1e-10, a_max=None)
                log_viols = np.log10(viols_safe)
                
                # Enumerate to keep track of the exact test Instance ID (0 to 999)
                for instance_id, (raw_val, log_val) in enumerate(zip(viols_safe, log_viols)):
                    plot_rows.append({
                        "Architecture": arch_name,
                        "Run": f"Run {run_idx + 1}",
                        "Instance_ID": instance_id,
                        "Raw_Max_Violation": raw_val,
                        "Log_Max_Violation": log_val
                    })

    if plot_rows:
        df_plot = pd.DataFrame(plot_rows)
        
        os.makedirs("result", exist_ok=True)
        
        # 1. Save the full raw data (25,000 rows)
        data_path_raw = f"result/violin_plot_data_case{bus_number}.csv"
        df_plot.to_csv(data_path_raw, index=False)
        print(f"Raw violin plot data successfully saved to: {data_path_raw}")
        
        # 2. NEW: Aggregate across the 5 runs (averaging per Instance_ID for each Architecture)
        # This collapses 25,000 rows into exactly 5,000 rows
        df_agg = df_plot.groupby(['Architecture', 'Run'], as_index=False)[['Raw_Max_Violation', 'Log_Max_Violation']].mean()
        
        # Save the aggregated data
        data_path_agg = f"result/violin_plot_data_case{bus_number}_aggregated.csv"
        df_agg.to_csv(data_path_agg, index=False)
        print(f"Aggregated violin plot data successfully saved to: {data_path_agg}")
        
        # PLOTTING: Using the pooled raw data (df_plot) to accurately show the full distribution variance
        plt.figure(figsize=(12, 6.5))
        
        palette = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
        # ax = sns.violinplot(
        #     data=df_plot,
        #     x="Architecture",
        #     y="Log_Max_Violation",
        #     density_norm="count",  
        #     inner="box",           
        #     cut=0,                 
        #     palette=palette[:df_plot["Architecture"].nunique()],
        #     linewidth=1.2,
        #     alpha=0.75
        # )

        architecture_order = df_plot["Architecture"].drop_duplicates().tolist()
        colors = sns.color_palette("Set2", n_colors=len(architecture_order))
        palette_map = dict(zip(architecture_order, colors))

        ax = sns.violinplot(
            data=df_plot,
            x="Architecture",
            y="Log_Max_Violation",
            hue="Architecture",
            order=architecture_order,
            hue_order=architecture_order,
            palette=palette_map,
            inner="quartile",
            density_norm="area",
            cut=0,
            legend=False
        )

        ax.axhline(
            y=-4.0,
            color="red",
            linestyle="--",
            linewidth=2
        )

        # Colored violin legend
        legend_handles = [
            Patch(
                facecolor=palette_map[architecture],
                edgecolor="black",
                label=architecture
            )
            for architecture in architecture_order
        ]

        # Feasibility-tolerance legend entry
        legend_handles.append(
            Line2D(
                [0], [0],
                color="red",
                linestyle="--",
                linewidth=2,
                label=r"Feasibility tolerance ($10^{-4}$ p.u.)"
            )
        )

        ax.legend(
            handles=legend_handles,
            title="Architecture",
            fontsize=9,
            title_fontsize=10,
            loc="lower right",
            bbox_to_anchor=(0.985, 0.085),
            borderaxespad=0,
            frameon=True,
            framealpha=0.95,
            edgecolor="gray"
        )
        
        plt.xticks(fontsize=10.5, fontweight='bold')
        
        # Add your threshold line
        plt.axhline(y=-4.0, color='r', linestyle='--', linewidth=2, label='Solver Tolerance ($10^{-4}$)')
        
        y_min = int(np.floor(df_plot["Log_Max_Violation"].min()))
        y_max = int(np.ceil(df_plot["Log_Max_Violation"].max()))
        tick_locs = np.arange(y_min, y_max + 1, 1)
        plt.yticks(tick_locs, [f"$10^{{{int(loc)}}}$" for loc in tick_locs], fontsize=11)
        
        plt.title(
            f"Maximum Constraint Violations: {bus_number}-Bus Case\n"
            f"Pooled across 5 runs ({mask.sum():,} test instances per run)",
            fontsize=14,
            fontweight="bold"
        )
        plt.xlabel("", fontsize=12) 
        plt.ylabel("Max Constraint Violation (p.u.)", fontsize=12)
        plt.grid(True, axis='y', linestyle='--', alpha=0.7)
        
        # ---------------------------------------------------------
        # UPDATED LEGEND CODE
        # ---------------------------------------------------------
        # 1. Grab all handles (the violin colors + the red line)
        handles, labels = ax.get_legend_handles_labels()
        
        # # 2. Re-draw the legend combined
        # plt.legend(
        #     handles=handles, 
        #     labels=labels, 
        #     fontsize=11, 
        #     loc='upper right',
        #     title="Legend",          # Optional: add a title to the legend box
        #     title_fontsize=12
        # )
        # ---------------------------------------------------------
        
        plt.tight_layout()
        plt.savefig(f"plot/violation_violinplots_pooled_case{bus_number}.pdf", format="pdf", bbox_inches="tight")
    else:
        print("No violation data available to plot.")