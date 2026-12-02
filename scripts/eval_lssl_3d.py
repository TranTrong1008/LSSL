import argparse
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
from scipy import stats
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import MRISingleDataset
from src.models.lssl_3d import LSSL3D


def resolve_group_order_and_control(diagnoses: pd.Series) -> tuple[list[str], str]:
    """Tự động nhận diện thứ tự nhóm bệnh lý cho cả ADNI1 và OASIS-2."""
    uniq = set(diagnoses.dropna().astype(str).unique())
    if {"Nondemented", "Demented"}.issubset(uniq):
        order = [g for g in ["Nondemented", "Converted", "Demented"] if g in uniq]
        return order, "Nondemented"
    if {"CN", "AD"}.issubset(uniq):
        order = [g for g in ["CN", "MCI", "AD"] if g in uniq]
        return order, "CN"
    if {"NC", "AD"}.issubset(uniq):
        order = [g for g in ["NC", "MCI", "AD"] if g in uniq]
        return order, "NC"
    order = sorted(uniq)
    return order, order[0]


def get_unit_tau(model: LSSL3D, input_size: int, device: torch.device) -> torch.Tensor:
    """Lấy vector hướng lão hóa đơn vị tau_hat = tau / ||tau||_2."""
    if hasattr(model, "tau"):
        tau = model.tau.detach().float().view(-1)
    else:
        dummy = torch.zeros((1, 1, input_size, input_size, input_size), device=device)
        with torch.no_grad():
            _, _, _, _, tau = model(dummy, dummy)
        tau = tau.detach().float().view(-1)
    return tau / (torch.norm(tau, p=2) + 1e-12)


@torch.no_grad()
def extract_latents(
    model: LSSL3D,
    volumes: np.ndarray,
    meta_df: pd.DataFrame,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    ds = MRISingleDataset(volumes, meta_df, label_map=None)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)

    model.eval()
    zs = []
    for x, _, _, _ in loader:
        x = x.to(device, non_blocking=True)
        z = model.encoder(x)
        zs.append(z.float().cpu().numpy())
    return np.concatenate(zs, axis=0)


def fit_quadratic_sm(ages: np.ndarray, brain_ages: np.ndarray, x_grid: np.ndarray):
    """Hồi quy đa thức bậc 2 bằng statsmodels OLS kèm 95% confidence interval."""
    X = np.column_stack([np.ones_like(ages), ages, ages**2])
    ols_model = sm.OLS(brain_ages, X).fit()

    Xg = np.column_stack([np.ones_like(x_grid), x_grid, x_grid**2])
    pred_df = ols_model.get_prediction(Xg).summary_frame(alpha=0.05)
    return ols_model, pred_df


def compute_subject_aging_speeds(df: pd.DataFrame) -> pd.DataFrame:
    """Tính Aging Speed (hệ số góc hồi quy tuyến tính của Brain Age theo tuổi thực) cho bệnh nhân >= 2 lần chụp."""
    records = []
    for subj_id, grp in df.groupby("subject_id"):
        grp_sorted = grp.sort_values("age")
        if len(grp_sorted) < 2:
            continue
        ages = grp_sorted["age"].to_numpy(dtype=np.float64)
        psi = grp_sorted["brain_age"].to_numpy(dtype=np.float64)
        span = float(ages[-1] - ages[0])
        if span <= 1e-6:
            continue

        reg = stats.linregress(ages, psi)
        # Lấy chẩn đoán lần chụp cuối (hoặc chẩn đoán chung trên OASIS-2)
        diag = str(grp_sorted["diagnosis"].iloc[-1])
        sex = str(grp_sorted["sex"].iloc[0]) if "sex" in grp_sorted.columns else "U"
        records.append(
            {
                "subject_id": subj_id,
                "diagnosis": diag,
                "sex": sex,
                "n_scans": len(grp_sorted),
                "age_baseline": float(ages[0]),
                "age_last": float(ages[-1]),
                "age_span": span,
                "aging_speed": float(reg.slope),
                "baseline_brain_age": float(psi[0]),
                "baseline_gap": float(psi[0] - ages[0]),
            }
        )
    return pd.DataFrame(records)


def format_p(p: float) -> str:
    if p < 1e-4:
        return f"p={p:.2e} (***)"
    if p < 1e-3:
        return f"p={p:.4f} (***)"
    if p < 1e-2:
        return f"p={p:.4f} (**)"
    if p < 0.05:
        return f"p={p:.4f} (*)"
    return f"p={p:.4f} (ns)"


def plot_fig4(
    df: pd.DataFrame,
    slopes_df: pd.DataFrame,
    group_order: list[str],
    out_path: Path,
    stats_lines: list[str],
) -> None:
    palette = {
        "Nondemented": "#2b83ba",
        "CN": "#2b83ba",
        "NC": "#2b83ba",
        "Converted": "#fdae61",
        "MCI": "#fdae61",
        "Demented": "#d7191c",
        "AD": "#d7191c",
    }
    fallback_colors = ["#2b83ba", "#fdae61", "#d7191c", "#abdda4"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 11), dpi=150)

    # --- Fig. 4a: Tổng thể Brain Age vs Chronological Age + đường cong bậc 2 ---
    ax = axes[0, 0]
    ages_all = df["age"].to_numpy(dtype=np.float64)
    ba_all = df["brain_age"].to_numpy(dtype=np.float64)
    x_grid = np.linspace(ages_all.min(), ages_all.max(), 200)
    ols_all, pred_all = fit_quadratic_sm(ages_all, ba_all, x_grid)
    r_all, p_all = stats.pearsonr(ages_all, ba_all)
    mae_all = float(np.mean(np.abs(ba_all - ages_all)))

    ax.scatter(
        ages_all,
        ba_all,
        alpha=0.45,
        s=22,
        color="#4c72b0",
        edgecolors="none",
        label="Scans",
    )
    ax.plot(x_grid, pred_all["mean"], color="#111111", lw=2.2, label="Quadratic Fit")
    ax.fill_between(
        x_grid,
        pred_all["mean_ci_lower"],
        pred_all["mean_ci_upper"],
        color="#111111",
        alpha=0.15,
        label="95% CI",
    )
    ax.plot(x_grid, x_grid, "--", color="gray", lw=1.2, alpha=0.7, label="y = x")
    ax.set_title(
        f"(a) Overall Brain Age vs. Age (r={r_all:.3f}, R²={ols_all.rsquared:.3f}, MAE={mae_all:.2f}y)"
    )
    ax.set_xlabel("Chronological Age (years)")
    ax.set_ylabel("Predicted Brain Age ψ (years)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    stats_lines.append(
        f"[Overall] N={len(df)} | Pearson r={r_all:.4f} (p={p_all:.2e}) | Quad R^2={ols_all.rsquared:.4f} | MAE={mae_all:.3f} yrs"
    )

    # --- Fig. 4b: Đường cong bậc 2 tách theo nhóm chẩn đoán ---
    ax = axes[0, 1]
    for i, g in enumerate(group_order):
        sub = df[df["diagnosis"] == g]
        if len(sub) < 4:
            continue
        col = palette.get(g, fallback_colors[i % len(fallback_colors)])
        a_g = sub["age"].to_numpy(dtype=np.float64)
        b_g = sub["brain_age"].to_numpy(dtype=np.float64)
        xg = np.linspace(a_g.min(), a_g.max(), 150)
        ols_g, pred_g = fit_quadratic_sm(a_g, b_g, xg)
        r_g, _ = stats.pearsonr(a_g, b_g)

        ax.scatter(a_g, b_g, alpha=0.35, s=20, color=col, edgecolors="none")
        ax.plot(
            xg,
            pred_g["mean"],
            color=col,
            lw=2.3,
            label=f"{g} (n={len(sub)}, r={r_g:.2f})",
        )
        ax.fill_between(
            xg, pred_g["mean_ci_lower"], pred_g["mean_ci_upper"], color=col, alpha=0.14
        )
        stats_lines.append(
            f"[Group {g}] N_scans={len(sub)} | Pearson r={r_g:.4f} | Quad R^2={ols_g.rsquared:.4f} | "
            f"Mean Gap (BA-Age)={np.mean(b_g - a_g):+.3f} ± {np.std(b_g - a_g):.3f}"
        )

    ax.plot(x_grid, x_grid, "--", color="gray", lw=1.2, alpha=0.7)
    ax.set_title("(b) Quadratic Brain Age Curves by Diagnosis")
    ax.set_xlabel("Chronological Age (years)")
    ax.set_ylabel("Predicted Brain Age ψ (years)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    # --- Fig. 4c: Quỹ đạo Brain Age dọc thời gian từng bệnh nhân ---
    ax = axes[1, 0]
    for i, g in enumerate(group_order):
        col = palette.get(g, fallback_colors[i % len(fallback_colors)])
        sub_df = df[df["diagnosis"] == g]
        first = True
        for _, grp in sub_df.groupby("subject_id"):
            if len(grp) < 2:
                continue
            grp_s = grp.sort_values("age")
            ax.plot(
                grp_s["age"],
                grp_s["brain_age"],
                color=col,
                alpha=0.45,
                lw=1.3,
                marker="o",
                markersize=2.5,
                label=g if first else None,
            )
            first = False
    ax.plot(x_grid, x_grid, "--", color="gray", lw=1.2, alpha=0.7)
    ax.set_title("(c) Individual Longitudinal Brain Age Trajectories (≥2 scans)")
    ax.set_xlabel("Chronological Age (years)")
    ax.set_ylabel("Predicted Brain Age ψ (years)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    # --- Fig. 4d: So sánh Aging Speed (slope) + Two-sample t-test ---
    ax = axes[1, 1]
    box_data = []
    valid_groups = []
    box_colors = []
    for i, g in enumerate(group_order):
        vals = (
            slopes_df.loc[slopes_df["diagnosis"] == g, "aging_speed"]
            .dropna()
            .to_numpy()
        )
        if len(vals) > 0:
            box_data.append(vals)
            valid_groups.append(g)
            box_colors.append(palette.get(g, fallback_colors[i % len(fallback_colors)]))

    bp = ax.boxplot(
        box_data,
        positions=np.arange(len(valid_groups)),
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.8},
    )
    for patch, col in zip(bp["boxes"], box_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.55)

    rng = np.random.default_rng(42)
    for pos, (vals, col) in enumerate(zip(box_data, box_colors)):
        jitter = rng.normal(0.0, 0.06, size=len(vals))
        ax.scatter(
            np.full_like(vals, pos) + jitter,
            vals,
            color=col,
            alpha=0.7,
            s=22,
            edgecolors="#222222",
            lw=0.4,
        )
        stats_lines.append(
            f"[Aging Speed {valid_groups[pos]}] N_subj={len(vals)} | "
            f"Mean={vals.mean():.4f} ± {vals.std():.4f} | Median={np.median(vals):.4f}"
        )

    # Two-sample t-test giữa mọi cặp nhóm
    stats_lines.append("\n--- TWO-SAMPLE T-TESTS (AGING SPEED) ---")
    y_max = max(np.percentile(v, 95) for v in box_data) if box_data else 1.0
    y_min = min(np.percentile(v, 5) for v in box_data) if box_data else 0.0
    y_span = max(y_max - y_min, 1.0)
    bar_step = 0.14 * y_span
    bar_y = y_max + 0.08 * y_span

    for idx_a, idx_b in combinations(range(len(valid_groups)), 2):
        g_a, g_b = valid_groups[idx_a], valid_groups[idx_b]
        v_a, v_b = box_data[idx_a], box_data[idx_b]
        t_eq, p_eq = stats.ttest_ind(v_a, v_b, equal_var=True)
        t_welch, p_welch = stats.ttest_ind(v_a, v_b, equal_var=False)
        stats_lines.append(
            f"{g_a} vs {g_b}: Student t={t_eq:+.3f}, p={p_eq:.4e} | Welch t={t_welch:+.3f}, p={p_welch:.4e}"
        )

        # Vẽ ngoặc hiển thị p-value (Welch t-test) lên biểu đồ
        ax.plot(
            [idx_a, idx_a, idx_b, idx_b],
            [bar_y, bar_y + 0.03 * y_span, bar_y + 0.03 * y_span, bar_y],
            color="#222222",
            lw=1.1,
        )
        ax.text(
            (idx_a + idx_b) / 2.0,
            bar_y + 0.04 * y_span,
            format_p(p_welch),
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
        bar_y += bar_step

    ax.axhline(1.0, ls="--", color="gray", lw=1.0, alpha=0.6)
    ax.set_xticks(np.arange(len(valid_groups)))
    ax.set_xticklabels([f"{g}\n(n={len(v)})" for g, v in zip(valid_groups, box_data)])
    ax.set_title("(d) Aging Speed (Slope of ψ over Age) & t-test")
    ax.set_ylabel("Aging Speed (Δψ / ΔAge)")
    ax.set_ylim(y_min - 0.15 * y_span, bar_y + 0.08 * y_span)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def plot_fig6_aging_synthesis(
    model: LSSL3D,
    latents: np.ndarray,
    tau_unit: np.ndarray,
    psi_raw: np.ndarray,
    df: pd.DataFrame,
    control_group: str,
    target_ages: list[int],
    mu_psi: float,
    std_psi: float,
    mu_age: float,
    std_age: float,
    sign: float,
    device: torch.device,
    out_path: Path,
) -> None:
    """
    Eq. 8: Tái tạo chuỗi ảnh não trung bình tại các mốc tuổi 60 -> 85:
        z_perp_mean = mean_{i in Control}(z_i - psi_raw_i * tau_hat)
        I_hat(a)    = Decoder(z_perp_mean + psi_raw(a) * tau_hat)
    Kèm bản đồ hiệu số I_hat(85) - I_hat(60) để quan sát giãn não thất & teo vỏ não.
    """
    ctrl_mask = (df["diagnosis"] == control_group).to_numpy()
    if ctrl_mask.sum() < 5:
        ctrl_mask = np.ones(len(df), dtype=bool)

    z_ctrl = latents[ctrl_mask]
    psi_ctrl = psi_raw[ctrl_mask]
    # Thành phần trực giao với tau_hat (hình thái giải phẫu trung bình độc lập với tuổi)
    z_perp_ctrl = z_ctrl - np.outer(psi_ctrl, tau_unit)
    z_perp_mean = z_perp_ctrl.mean(axis=0)

    model.eval()
    recon_vols = []
    for age_target in target_ages:
        # Ánh xạ ngược từ tuổi đích (60..85) về tọa độ tiềm ẩn gốc psi_raw
        psi_target = mu_psi + sign * ((age_target - mu_age) / std_age) * std_psi
        z_a = z_perp_mean + psi_target * tau_unit
        z_tensor = torch.from_numpy(z_a.astype(np.float32)).unsqueeze(0).to(device)
        vol_a = model.decoder(z_tensor).squeeze().float().cpu().numpy()
        recon_vols.append(vol_a)

    diff_vol = recon_vols[-1] - recon_vols[0]
    n_cols = len(target_ages) + 1  # Các mốc tuổi + cột hiệu số (85 - 60)
    d, h, w = recon_vols[0].shape
    plane_names = ["Axial", "Coronal", "Sagittal"]

    fig, axes = plt.subplots(3, n_cols, figsize=(2.4 * n_cols, 7.2), dpi=160)

    def get_planes(vol: np.ndarray):
        return [vol[:, :, w // 2], vol[:, h // 2, :], vol[d // 2, :, :]]

    for col_idx, (age_t, vol) in enumerate(zip(target_ages, recon_vols)):
        planes = get_planes(vol)
        for row_idx, sl in enumerate(planes):
            ax = axes[row_idx, col_idx]
            ax.imshow(np.rot90(sl), cmap="gray", vmin=-2.0, vmax=2.0)
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(f"Age {age_t}", fontsize=10.5, fontweight="bold")
            if col_idx == 0:
                ax.text(
                    -0.12,
                    0.5,
                    plane_names[row_idx],
                    transform=ax.transAxes,
                    va="center",
                    ha="right",
                    fontsize=10.5,
                    fontweight="bold",
                    rotation=90,
                )

    # Cột cuối: Bản đồ thay đổi giải phẫu I(85) - I(60)
    diff_planes = get_planes(diff_vol)
    vmax_diff = max(float(np.percentile(np.abs(diff_vol), 99.5)), 0.1)
    for row_idx, sl in enumerate(diff_planes):
        ax = axes[row_idx, -1]
        im = ax.imshow(np.rot90(sl), cmap="coolwarm", vmin=-vmax_diff, vmax=vmax_diff)
        ax.axis("off")
        if row_idx == 0:
            ax.set_title(
                f"Δ({target_ages[-1]}−{target_ages[0]})",
                fontsize=10.5,
                fontweight="bold",
                color="#b2182b",
            )

    fig.colorbar(
        im, ax=axes[:, -1], fraction=0.046, pad=0.04, label="Intensity Change (Z-score)"
    )
    fig.suptitle(
        f"Fig. 6 — Mean Brain Aging Trajectory via Eq. 8 (Control: {control_group})",
        fontsize=12.5,
        y=0.99,
    )
    fig.tight_layout(rect=[0.03, 0, 0.96, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Đánh giá LSSL 3D, phân tích Brain Age và vẽ Fig. 4 & Fig. 6"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Thư mục chứa mri_volumes.npy và metadata.csv",
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Đường dẫn best_lssl3d.pt"
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Thư mục lưu biểu đồ và bảng thống kê",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--ages",
        type=int,
        nargs="+",
        default=[60, 65, 70, 75, 80, 85],
        help="Các mốc tuổi cho Fig. 6",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    input_size = int(cfg.get("input_size", 64))
    latent_dim = int(cfg.get("latent_dim", 512))

    model = LSSL3D(input_size=input_size, latent_dim=latent_dim).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    volumes = np.load(data_dir / "mri_volumes.npy")
    meta_df = pd.read_csv(data_dir / "metadata.csv")
    group_order, control_group = resolve_group_order_and_control(meta_df["diagnosis"])
    print(f"Nhóm chẩn đoán: {group_order} | Nhóm đối chứng: {control_group}")

    # 1. Trích xuất z và tính psi = z^T * tau_hat
    latents = extract_latents(
        model, volumes, meta_df, batch_size=args.batch_size, device=device
    )
    tau_unit = get_unit_tau(model, input_size=input_size, device=device).cpu().numpy()
    psi_raw = latents @ tau_unit

    ages = meta_df["age"].to_numpy(dtype=np.float64)
    r_raw, _ = stats.pearsonr(ages, psi_raw)
    sign = (
        1.0 if r_raw >= 0 else -1.0
    )  # Đảm bảo chiều tăng của psi khớp chiều tăng tuổi

    # 2. Chuẩn hóa mean/std của psi theo tuổi thực của tập dữ liệu
    mu_psi, std_psi = float(psi_raw.mean()), float(psi_raw.std() + 1e-12)
    mu_age, std_age = float(ages.mean()), float(ages.std() + 1e-12)
    brain_age = mu_age + sign * ((psi_raw - mu_psi) / std_psi) * std_age

    pred_df = meta_df.copy()
    pred_df["psi_raw"] = psi_raw
    pred_df["brain_age"] = brain_age
    pred_df["brain_age_gap"] = brain_age - ages
    pred_df.to_csv(out_dir / "brain_age_predictions.csv", index=False)

    # 3. Tính Aging Speed cho từng bệnh nhân có >= 2 lần chụp
    slopes_df = compute_subject_aging_speeds(pred_df)
    slopes_df.to_csv(out_dir / "subject_aging_slopes.csv", index=False)

    # 4. Vẽ Fig. 4 & xuất báo cáo thống kê
    stats_lines = [
        f"Checkpoint: {args.checkpoint} (epoch={ckpt.get('epoch')})",
        f"Raw Pearson r(psi, age) = {r_raw:+.4f} (sign={sign:+.0f})",
        f"Groups: {group_order} | Control: {control_group}",
        "",
    ]
    plot_fig4(
        pred_df,
        slopes_df,
        group_order,
        out_dir / "fig4_brain_age_analysis.png",
        stats_lines,
    )

    # Kiểm định giới tính (tham khảo Section 5) nếu có đủ dữ liệu M/F
    if "sex" in slopes_df.columns:
        sex_vals = slopes_df["sex"].astype(str).str.upper()
        m_sp = slopes_df.loc[sex_vals == "M", "aging_speed"].to_numpy()
        f_sp = slopes_df.loc[sex_vals == "F", "aging_speed"].to_numpy()
        if len(m_sp) >= 3 and len(f_sp) >= 3:
            t_sex, p_sex = stats.ttest_ind(m_sp, f_sp, equal_var=False)
            stats_lines.append(
                f"\n--- SEX EFFECT (AGING SPEED) ---\n"
                f"Male (n={len(m_sp)}): {m_sp.mean():.4f}±{m_sp.std():.4f} vs "
                f"Female (n={len(f_sp)}): {f_sp.mean():.4f}±{f_sp.std():.4f} | Welch t={t_sex:+.3f}, p={p_sex:.4e}"
            )

    report_text = "\n".join(stats_lines)
    (out_dir / "stats_report.txt").write_text(report_text, encoding="utf-8")
    print("\n" + report_text)

    # 5. Vẽ Fig. 6 (Eq. 8)
    plot_fig6_aging_synthesis(
        model=model,
        latents=latents,
        tau_unit=tau_unit,
        psi_raw=psi_raw,
        df=pred_df,
        control_group=control_group,
        target_ages=args.ages,
        mu_psi=mu_psi,
        std_psi=std_psi,
        mu_age=mu_age,
        std_age=std_age,
        sign=sign,
        device=device,
        out_path=out_dir / "fig6_mean_brain_aging.png",
    )
    print(f"\nĐã xuất đầy đủ Fig. 4, Fig. 6 và báo cáo thống kê tại: {out_dir}")


if __name__ == "__main__":
    main()
