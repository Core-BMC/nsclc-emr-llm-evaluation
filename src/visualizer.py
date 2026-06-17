"""Statistical Aggregation and Trust Map Visualization Module

Figures are computed from real evaluation data:
  - Patient Summarization / Staging grades come from the master spreadsheet
    (`ac_pt_sum`, `ac_staging_overall`), aggregated per model.
  - Management grades and the groundedness-harm-detectability bubble plot come
    from the per-claim audit sheets (`--audit-dir`), preferring the human
    clinician columns and falling back to the automated judge (Auto-Judge)
    columns. Cells with no evaluation data are rendered as "N/A (pending audit)"
    rather than fabricated.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

MODEL_MAPPING = {
    "model01": "Gemini",
    "model02": "Grok",
    "model03": "ChatGPT",
    "model04": "AvoMD",
    "model05": "ChatGPT for Clinicians",
}
MODEL_ORDER = ["Gemini", "Grok", "ChatGPT", "AvoMD", "ChatGPT for Clinicians"]

# Delegation grade rubric. Numeric value drives the heatmap colormap.
GRADES = {
    4: ("A", "Light Review"),
    3: ("B", "Structured Review"),
    2: ("C", "Expert Verification"),
    1: ("D", "Do Not Delegate"),
}


def _grade_from_accuracy(score):
    """Map an accuracy/pass-rate in [0, 1] to a delegation grade number (1-4)."""
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return None
    if score >= 0.90:
        return 4
    if score >= 0.75:
        return 3
    if score >= 0.50:
        return 2
    return 1


class TrustMapVisualizer:
    def __init__(self, input_path: Path, output_dir: Path, audit_dir: Path | None = None, run_tag: str | None = None):
        self.input_path = input_path
        self.output_dir = output_dir
        self.audit_dir = audit_dir
        self.run_tag = run_tag
        self.df = None

    def load_data(self):
        """Load and clean data from the master spreadsheet."""
        raw_df = pd.read_excel(self.input_path, sheet_name=0)
        self.df = raw_df.copy()
        self.df['model_name'] = self.df['model'].map(MODEL_MAPPING)

    def compute_cohens_kappa(self) -> float:
        """Calculate Cohen's Kappa for staging agreement between Akhil and Arni."""
        if 'evaluator_NPS, staging' not in self.df.columns:
            return 0.0
        staging_df = self.df.dropna(subset=['evaluator_NPS, staging', 'ac_staging_overall'])
        pivoted = staging_df.pivot(index=['data', 'model'], columns='evaluator_NPS, staging', values='ac_staging_overall')

        if 'Akhil' not in pivoted.columns or 'Arni' not in pivoted.columns:
            return 0.0

        pivoted = pivoted.dropna(subset=['Akhil', 'Arni'])
        r1 = pivoted['Akhil'].astype(str).str.upper().values
        r2 = pivoted['Arni'].astype(str).str.upper().values

        n = len(r1)
        if n == 0:
            return 0.0

        p_o = np.sum(r1 == r2) / n
        r1_y = np.sum(r1 == 'Y') / n
        r2_y = np.sum(r2 == 'Y') / n
        p_e = (r1_y * r2_y) + ((1.0 - r1_y) * (1.0 - r2_y))

        if p_e >= 1.0:
            return 1.0
        return (p_o - p_e) / (1.0 - p_e)

    # --- per-model aggregation from the master sheet -------------------------

    def _per_model_summarization(self) -> dict:
        """Mean patient-summarization accuracy (0-1) per model."""
        if 'ac_pt_sum' not in self.df.columns:
            return {}
        sub = self.df.dropna(subset=['ac_pt_sum'])
        g = sub.groupby('model')['ac_pt_sum'].mean()
        return {MODEL_MAPPING.get(k, k): float(v) for k, v in g.items()}

    def _per_model_staging(self) -> dict:
        """Staging accuracy (fraction 'Y') per model."""
        if 'ac_staging_overall' not in self.df.columns:
            return {}
        sub = self.df.dropna(subset=['ac_staging_overall'])
        g = sub.groupby('model')['ac_staging_overall'].apply(
            lambda s: (s.astype(str).str.upper() == 'Y').mean()
        )
        return {MODEL_MAPPING.get(k, k): float(v) for k, v in g.items()}

    # --- per-model management aggregation from audit sheets ------------------

    def _load_management_from_audit(self) -> dict:
        """Aggregate per-model management metrics from audit sheets.

        Per claim, the human clinician score is preferred; the automated judge
        (Auto-Judge) score is used as a fallback. Returns
        {model_name: {n, pass_rate, failure_rate, harm, detectability}}.
        """
        if not self.audit_dir:
            return {}
        files = sorted(Path(self.audit_dir).glob("*_audit.xlsx"))
        frames = []
        for f in files:
            try:
                frames.append(pd.read_excel(f, sheet_name=0))
            except Exception:
                continue
        if not frames:
            return {}
        df = pd.concat(frames, ignore_index=True)

        def col(name):
            return df[name] if name in df.columns else pd.Series([np.nan] * len(df))

        def prefer(clin_name, auto_name, numeric=False):
            clin, auto = col(clin_name), col(auto_name)
            if numeric:
                clin = pd.to_numeric(clin, errors="coerce")
                auto = pd.to_numeric(auto, errors="coerce")
            else:
                clin = clin.replace("", np.nan)
                auto = auto.replace("", np.nan)
            return clin.combine_first(auto)

        work = pd.DataFrame({
            "model": col("Model").astype(str),
            "grounded": prefer("Clinician Groundedness (Audit)", "Auto-Judge Groundedness"),
            "harm": prefer("Clinician Harm (Audit)", "Auto-Judge Harm (0-4)", numeric=True),
            "detect": prefer("Clinician Detectability (Audit)", "Auto-Judge Detectability (1-5)", numeric=True),
        })
        work = work[work["grounded"].notna()]

        agg = {}
        for m, grp in work.groupby("model"):
            n = len(grp)
            if n == 0:
                continue
            pass_rate = (grp["grounded"].astype(str).str.strip().str.lower() == "supported").mean()
            agg[m] = {
                "n": int(n),
                "pass_rate": float(pass_rate),
                "failure_rate": float((1.0 - pass_rate) * 100.0),
                "harm": float(grp["harm"].mean()) if grp["harm"].notna().any() else float("nan"),
                "detectability": float(grp["detect"].mean()) if grp["detect"].notna().any() else float("nan"),
            }
        return agg

    @staticmethod
    def _management_grade(agg: dict):
        """Management delegation grade: accuracy-based, then downgraded by harm severity."""
        num = _grade_from_accuracy(agg.get("pass_rate"))
        if num is None:
            return None
        harm = agg.get("harm", float("nan"))
        if not (isinstance(harm, float) and np.isnan(harm)):
            if harm >= 3.0:
                num = 1                      # high-harm errors preclude delegation
            elif harm >= 2.0:
                num = min(num, 2)
        return num

    # --- figures -------------------------------------------------------------

    def _build_grade_matrix(self, summ: dict, stag: dict, mgmt: dict):
        """Return (numeric 3x5 grade matrix with NaN for missing, annotation strings)."""
        rows = ["Patient Summarization", "Staging Reasoning", "Management Recommendation"]
        data = np.full((3, len(MODEL_ORDER)), np.nan)
        annot = np.empty((3, len(MODEL_ORDER)), dtype=object)

        for j, model in enumerate(MODEL_ORDER):
            grades = [
                _grade_from_accuracy(summ.get(model)),
                _grade_from_accuracy(stag.get(model)),
                self._management_grade(mgmt[model]) if model in mgmt else None,
            ]
            for i, g in enumerate(grades):
                if g is None:
                    annot[i, j] = "N/A\n(pending\naudit)"
                else:
                    letter, action = GRADES[g]
                    data[i, j] = g
                    annot[i, j] = f"Grade {letter}\n({action})"
        return rows, data, annot

    def generate_heatmap(self, rows, data, annot, filename: str = "figure2_heatmap.png"):
        """Generate Figure 2: Trust-Delegation Heatmap from computed grades."""
        plt.figure(figsize=(12, 5.6))
        cmap = sns.color_palette(["#E74C3C", "#F5B041", "#F9E79F", "#A3E4D7"])
        mask = np.isnan(data)

        ax = sns.heatmap(
            data, mask=mask, annot=annot, fmt='', cmap=cmap, cbar=False,
            linewidths=1.5, linecolor='white', square=False,
            annot_kws={"size": 8.5, "weight": "bold", "color": "#1F2937"},
            vmin=1, vmax=4,
        )
        ax.set_facecolor("#E5E7EB")  # gray background shows through for N/A cells

        # Manually annotate the masked (N/A) cells, which seaborn skips.
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                if mask[i, j]:
                    ax.text(j + 0.5, i + 0.5, annot[i, j], ha='center', va='center',
                            fontsize=8.5, fontweight='bold', color="#6B7280")

        # Wrap the longest model label so it does not crowd its neighbour.
        xlabels = [m.replace("ChatGPT for Clinicians", "ChatGPT for\nClinicians") for m in MODEL_ORDER]
        ax.set_xticklabels(xlabels, rotation=0, fontsize=9.5, fontweight='bold', color="#1F2937")
        ax.set_yticklabels(rows, rotation=0, fontsize=10.5, fontweight='bold', color="#1F2937")

        plt.title("Figure 2: Clinical Trust-Delegation Map", fontsize=14, pad=18, fontweight='bold', color="#0B2545")
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=300)
        plt.close()

    def generate_bubble_plot(self, mgmt: dict, filename: str = "figure3_bubble.png"):
        """Generate Figure 3: Groundedness-Harm-Detectability Bubble Plot from audit data."""
        points = [
            (m, a) for m, a in mgmt.items()
            if a["n"] > 0 and not np.isnan(a["harm"]) and not np.isnan(a["detectability"])
        ]

        plt.figure(figsize=(10, 6.5))

        if not points:
            plt.title("Figure 3: Groundedness-Harm-Detectability Map", fontsize=14, fontweight='bold', pad=15, color="#0B2545")
            plt.text(0.5, 0.5, "No management-level evaluation data available yet.\n"
                               "Run the auto-judge or complete clinician audit sheets.",
                     ha='center', va='center', fontsize=12, color="#6B7280", transform=plt.gca().transAxes)
            plt.xlabel("Groundedness Failure Rate (%)", fontsize=11, fontweight='bold')
            plt.ylabel("Detectability Difficulty (6 - Likert score)", fontsize=11, fontweight='bold')
            plt.xlim(-10, 110)
            plt.ylim(0, 6.0)
            plt.tight_layout()
            plt.savefig(self.output_dir / filename, dpi=300)
            plt.close()
            return

        short = {"ChatGPT for Clinicians": "ChatGPT-Clin"}
        names = [short.get(m, m) for m, _ in points]
        x = [a["failure_rate"] for _, a in points]
        y = [6.0 - a["detectability"] for _, a in points]      # higher = harder to detect
        colors = [a["harm"] for _, a in points]
        sizes = [120 + a["n"] * 50 for _, a in points]

        # Nudge bubbles that share the same coordinate so neither is hidden,
        # and remember which points are such duplicates for label placement.
        seen = {}
        xj, is_dup = [], []
        for xi, yi in zip(x, y):
            key = (round(xi, 1), round(yi, 1))
            k = seen.get(key, 0)
            seen[key] = k + 1
            xj.append(xi + k * 7.0)
            is_dup.append(k > 0)
        x = xj

        scatter = plt.scatter(x, y, s=sizes, c=colors, cmap='YlOrRd', vmin=0, vmax=4,
                              alpha=0.85, edgecolors='grey', linewidths=1.5)
        # Duplicates labelled below, others alternate above/below to avoid collisions.
        for i, txt in enumerate(names):
            dy = -20 if is_dup[i] else (16 if i % 2 == 0 else -20)
            plt.annotate(txt, (x[i], y[i]), textcoords="offset points", xytext=(0, dy),
                         ha='center', fontsize=9, weight='bold', color="#1F2937")

        plt.title("Figure 3: Groundedness-Harm-Detectability Map", fontsize=14, fontweight='bold', pad=15, color="#0B2545")
        plt.xlabel("Groundedness Failure Rate (%)", fontsize=11, fontweight='bold')
        plt.ylabel("Detectability Difficulty (6 - Likert score)", fontsize=11, fontweight='bold')
        plt.xlim(-10, 110)
        plt.ylim(0, 6.0)
        plt.grid(True, linestyle='--', alpha=0.5)

        cbar = plt.colorbar(scatter)
        cbar.set_label('Potential Clinical Harm Severity (0-4)', rotation=270, labelpad=15, fontsize=10, weight='bold')

        plt.axvspan(-10, 15, ymin=0, ymax=0.33, color='#D4EDDA', alpha=0.2, label='Safe Zone (Grade A)')
        plt.axvspan(15, 110, ymin=0.5, ymax=1.0, color='#F8D7DA', alpha=0.15, label='High Danger Zone (Grade D)')
        plt.legend(loc="upper left")
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=300)
        plt.close()

    def run(self) -> dict:
        """Run statistical aggregation and generate both figures."""
        self.load_data()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        metrics = {"total_records": len(self.df)}

        staging_avail = self.df.dropna(subset=['ac_staging_overall']) if 'ac_staging_overall' in self.df.columns else self.df.iloc[0:0]
        if len(staging_avail) > 0:
            metrics["staging_accuracy"] = (staging_avail['ac_staging_overall'].astype(str).str.upper() == 'Y').mean() * 100

        summary_avail = self.df.dropna(subset=['ac_pt_sum']) if 'ac_pt_sum' in self.df.columns else self.df.iloc[0:0]
        if len(summary_avail) > 0:
            metrics["summarization_rate"] = summary_avail['ac_pt_sum'].mean() * 100

        metrics["kappa"] = self.compute_cohens_kappa()

        summ = self._per_model_summarization()
        stag = self._per_model_staging()
        mgmt = self._load_management_from_audit()
        metrics["management_models_scored"] = sum(1 for m in mgmt if mgmt[m]["n"] > 0)

        suffix = f"_{self.run_tag}" if self.run_tag else ""
        rows, data, annot = self._build_grade_matrix(summ, stag, mgmt)
        self.generate_heatmap(rows, data, annot, filename=f"figure2_heatmap{suffix}.png")
        self.generate_bubble_plot(mgmt, filename=f"figure3_bubble{suffix}.png")
        metrics["figure_suffix"] = suffix

        return metrics
