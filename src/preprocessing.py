import json
import os
import urllib.request
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import torch

DATA_URLS = [
    "https://raw.githubusercontent.com/chriskhanhtran/fico-default-risk/master/data/heloc_dataset_v1.csv",
    "https://raw.githubusercontent.com/benoitparis/explainable-challenge/master/heloc_dataset_v1.csv",
]

FEATURE_METADATA = {
    "ExternalRiskEstimate": {
        "index": 0,
        "group": "risk_score",
        "description": "Consolidated credit bureau risk score (higher indicates lower risk)",
        "unit": "score_points",
        "mutability": "consolidated_macro_score",
        "raw_range": [33, 94],
        "special_codes": [-9],
        "delta_raw_unit": 1.0,
        "step_rationale": "1 credit score point",
    },
    "MSinceOldestTradeOpen": {
        "index": 1,
        "group": "credit_age_and_trades",
        "description": "Months since oldest trade account opened",
        "unit": "months",
        "mutability": "monotonic_aging",
        "raw_range": [2, 803],
        "special_codes": [-8],
        "delta_raw_unit": 12.0,
        "step_rationale": "12 months (1 year of credit history)",
    },
    "MSinceMostRecentTradeOpen": {
        "index": 2,
        "group": "credit_age_and_trades",
        "description": "Months since most recent trade account opened",
        "unit": "months",
        "mutability": "monotonic_aging",
        "raw_range": [0, 383],
        "special_codes": [],
        "delta_raw_unit": 3.0,
        "step_rationale": "3 months (1 quarter)",
    },
    "AverageMInFile": {
        "index": 3,
        "group": "credit_age_and_trades",
        "description": "Average months in file across all trade accounts",
        "unit": "months",
        "mutability": "monotonic_aging",
        "raw_range": [4, 383],
        "special_codes": [],
        "delta_raw_unit": 6.0,
        "step_rationale": "6 months (half-year average account age)",
    },
    "NumSatisfactoryTrades": {
        "index": 4,
        "group": "credit_age_and_trades",
        "description": "Number of satisfactory trade accounts",
        "unit": "count",
        "mutability": "historical_slow",
        "raw_range": [0, 79],
        "special_codes": [],
        "delta_raw_unit": 1.0,
        "step_rationale": "1 satisfactory trade account",
    },
    "NumTrades60Ever2DerogPubRec": {
        "index": 5,
        "group": "delinquency",
        "description": "Number of trades 60+ days past due or derogatory public record",
        "unit": "count",
        "mutability": "historical_immutable",
        "raw_range": [0, 19],
        "special_codes": [],
        "delta_raw_unit": 1.0,
        "step_rationale": "1 trade 60+ days past due",
    },
    "NumTrades90Ever2DerogPubRec": {
        "index": 6,
        "group": "delinquency",
        "description": "Number of trades 90+ days past due",
        "unit": "count",
        "mutability": "historical_immutable",
        "raw_range": [0, 19],
        "special_codes": [],
        "delta_raw_unit": 1.0,
        "step_rationale": "1 trade 90+ days past due",
    },
    "PercentTradesNeverDelq": {
        "index": 7,
        "group": "delinquency",
        "description": "Percentage of trades never delinquent",
        "unit": "percentage",
        "mutability": "historical_immutable",
        "raw_range": [0, 100],
        "special_codes": [],
        "delta_raw_unit": 2.0,
        "step_rationale": "2 percentage points of non-delinquent trades",
    },
    "MSinceMostRecentDelq": {
        "index": 8,
        "group": "delinquency",
        "description": "Months since most recent delinquency (-7 means never delinquent)",
        "unit": "months",
        "mutability": "monotonic_aging",
        "raw_range": [0, 83],
        "special_codes": [-7, -8],
        "delta_raw_unit": 3.0,
        "step_rationale": "3 months since most recent delinquency",
    },
    "MaxDelq2PublicRecLast12M": {
        "index": 9,
        "group": "delinquency",
        "description": "Maximum delinquency in last 12 months (0=derogatory, 1=120+d, 2=90d, 3=60d, 4=30d, 5=unknown, 6=current with older delq, 7=never delinquent; 9=special other mapped to 7)",
        "unit": "ordinal_code",
        "mutability": "historical_immutable",
        "raw_range": [0, 7],
        "special_codes": [9],
        "delta_raw_unit": 1.0,
        "step_rationale": "1 ordinal delinquency rating step",
    },
    "MaxDelqEver": {
        "index": 10,
        "group": "delinquency",
        "description": "Maximum delinquency ever recorded (2=derogatory, 3=120+d, 4=90d, 5=60d, 6=30d, 7=unknown, 8=never delinquent)",
        "unit": "ordinal_code",
        "mutability": "historical_immutable",
        "raw_range": [2, 8],
        "special_codes": [],
        "delta_raw_unit": 1.0,
        "step_rationale": "1 ordinal delinquency rating step",
    },
    "NumTotalTrades": {
        "index": 11,
        "group": "credit_age_and_trades",
        "description": "Total number of credit trades",
        "unit": "count",
        "mutability": "historical_slow",
        "raw_range": [0, 104],
        "special_codes": [],
        "delta_raw_unit": 1.0,
        "step_rationale": "1 total trade account",
    },
    "NumTradesOpeninLast12M": {
        "index": 12,
        "group": "inquiries",
        "description": "Number of trades opened in last 12 months",
        "unit": "count",
        "mutability": "historical_slow",
        "raw_range": [0, 19],
        "special_codes": [],
        "delta_raw_unit": 1.0,
        "step_rationale": "1 trade opened in last 12 months",
    },
    "PercentInstallTrades": {
        "index": 13,
        "group": "utilization_and_balances",
        "description": "Percentage of installment trades",
        "unit": "percentage",
        "mutability": "short_term_mutable",
        "raw_range": [0, 100],
        "special_codes": [],
        "delta_raw_unit": 2.0,
        "step_rationale": "2 percentage points of installment trades",
    },
    "MSinceMostRecentInqexcl7days": {
        "index": 14,
        "group": "inquiries",
        "description": "Months since most recent inquiry excluding last 7 days (-8 means no usable inquiries; -7 means inquiry within last 7 days)",
        "unit": "months",
        "mutability": "monotonic_aging",
        "raw_range": [0, 24],
        "special_codes": [-7, -8],
        "delta_raw_unit": 1.0,
        "step_rationale": "1 month since most recent inquiry",
    },
    "NumInqLast6M": {
        "index": 15,
        "group": "inquiries",
        "description": "Number of inquiries in last 6 months",
        "unit": "count",
        "mutability": "short_term_mutable",
        "raw_range": [0, 66],
        "special_codes": [],
        "delta_raw_unit": 1.0,
        "step_rationale": "1 credit inquiry in last 6 months",
    },
    "NumInqLast6Mexcl7days": {
        "index": 16,
        "group": "inquiries",
        "description": "Number of inquiries in last 6 months excluding last 7 days",
        "unit": "count",
        "mutability": "short_term_mutable",
        "raw_range": [0, 66],
        "special_codes": [],
        "delta_raw_unit": 1.0,
        "step_rationale": "1 credit inquiry in last 6 months excl. 7 days",
    },
    "NetFractionRevolvingBurden": {
        "index": 17,
        "group": "utilization_and_balances",
        "description": "Revolving balance divided by revolving credit limit percentage",
        "unit": "percentage",
        "mutability": "short_term_mutable",
        "raw_range": [0, 232],
        "special_codes": [-8],
        "delta_raw_unit": 3.0,
        "step_rationale": "3 percentage points of revolving utilization",
    },
    "NetFractionInstallBurden": {
        "index": 18,
        "group": "utilization_and_balances",
        "description": "Installment balance divided by original loan amount percentage",
        "unit": "percentage",
        "mutability": "short_term_mutable",
        "raw_range": [0, 471],
        "special_codes": [-8],
        "delta_raw_unit": 5.0,
        "step_rationale": "5 percentage points of installment utilization",
    },
    "NumRevolvingTradesWBalance": {
        "index": 19,
        "group": "utilization_and_balances",
        "description": "Number of revolving trades with active balance",
        "unit": "count",
        "mutability": "short_term_mutable",
        "raw_range": [0, 32],
        "special_codes": [-8],
        "delta_raw_unit": 1.0,
        "step_rationale": "1 revolving trade with active balance",
    },
    "NumInstallTradesWBalance": {
        "index": 20,
        "group": "utilization_and_balances",
        "description": "Number of installment trades with active balance",
        "unit": "count",
        "mutability": "short_term_mutable",
        "raw_range": [0, 23],
        "special_codes": [-8],
        "delta_raw_unit": 1.0,
        "step_rationale": "1 installment trade with active balance",
    },
    "NumBank2NatlTradesWHighUtilization": {
        "index": 21,
        "group": "utilization_and_balances",
        "description": "Number of bankcard or national trades with high utilization",
        "unit": "count",
        "mutability": "short_term_mutable",
        "raw_range": [0, 18],
        "special_codes": [-8],
        "delta_raw_unit": 1.0,
        "step_rationale": "1 high-utilization bankcard/national trade",
    },
    "PercentTradesWBalance": {
        "index": 22,
        "group": "utilization_and_balances",
        "description": "Percentage of trades with active balance",
        "unit": "percentage",
        "mutability": "short_term_mutable",
        "raw_range": [0, 100],
        "special_codes": [-8],
        "delta_raw_unit": 2.0,
        "step_rationale": "2 percentage points of trades with active balance",
    },
}


def download_heloc_dataset(output_path="data/heloc_dataset_v1.csv"):
    """Download the FICO HELOC CSV from mirror URLs if not already cached locally."""
    if os.path.exists(output_path):
        print(f"Dataset already present at {output_path}")
        return output_path

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    last_err = None
    for url in DATA_URLS:
        try:
            print(f"Downloading FICO HELOC dataset from {url}...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read()
            with open(output_path, "wb") as f:
                f.write(data)
            print(f"Dataset saved to {output_path} ({len(data)} bytes)")
            return output_path
        except Exception as e:
            last_err = e
            print(f"Download failed from {url}: {e}")

    raise RuntimeError(f"Could not download HELOC dataset: {last_err}")


def build_domain_metadata(feature_names):
    """Group feature names and indices by domain category and mutability class."""
    groups = {}
    mutability_groups = {}
    for name in feature_names:
        meta = FEATURE_METADATA.get(name, {})
        grp = meta.get("group", "other")
        mut = meta.get("mutability", "other")
        groups.setdefault(grp, []).append(name)
        mutability_groups.setdefault(mut, []).append(name)

    mutable_indices = [
        FEATURE_METADATA[name]["index"]
        for name in mutability_groups.get("short_term_mutable", [])
    ]
    utilization_indices = [
        FEATURE_METADATA[name]["index"]
        for name in groups.get("utilization_and_balances", [])
    ]
    delinquency_indices = [
        FEATURE_METADATA[name]["index"]
        for name in groups.get("delinquency", [])
    ]

    domain_meta = {
        "dataset": "FICO HELOC v1",
        "num_features": len(feature_names),
        "target_mapping": {"Good": 1, "Bad": 0},
        "feature_names": feature_names,
        "feature_indices": {name: i for i, name in enumerate(feature_names)},
        "semantic_groups": groups,
        "mutability_groups": mutability_groups,
        "mutable_indices_p2": sorted(mutable_indices),
        "utilization_indices": sorted(utilization_indices),
        "delinquency_indices": sorted(delinquency_indices),
        "features": {name: FEATURE_METADATA[name] for name in feature_names},
    }
    return domain_meta


def audit_severe_delinquency_labels(
    clean_features: pd.DataFrame,
    clean_y: np.ndarray,
    X_train_raw: pd.DataFrame,
    y_train: np.ndarray,
    X_val_raw: pd.DataFrame,
    y_val: np.ndarray,
    X_test_raw: pd.DataFrame,
    y_test: np.ndarray,
) -> dict:
    """Count Good (y=1) vs Bad (y=0) labels across severe-delinquency subsets."""
    conditions = {
        "max_delq_12m_derog_or_delq_le4": {
            "rule": "MaxDelq2PublicRecLast12M <= 4",
            "fn": lambda d: d["MaxDelq2PublicRecLast12M"] <= 4,
        },
        "max_delq_12m_severe_le2": {
            "rule": "MaxDelq2PublicRecLast12M <= 2",
            "fn": lambda d: d["MaxDelq2PublicRecLast12M"] <= 2,
        },
        "max_delq_12m_derogatory_eq0": {
            "rule": "MaxDelq2PublicRecLast12M == 0",
            "fn": lambda d: d["MaxDelq2PublicRecLast12M"] == 0,
        },
        "trades_90d_ever_ge1": {
            "rule": "NumTrades90Ever2DerogPubRec >= 1",
            "fn": lambda d: d["NumTrades90Ever2DerogPubRec"] >= 1,
        },
        "trades_90d_ever_ge3": {
            "rule": "NumTrades90Ever2DerogPubRec >= 3",
            "fn": lambda d: d["NumTrades90Ever2DerogPubRec"] >= 3,
        },
        "pct_never_delq_le50": {
            "rule": "PercentTradesNeverDelq <= 50",
            "fn": lambda d: d["PercentTradesNeverDelq"] <= 50,
        },
        "p3_core_high_risk_pool": {
            "rule": (
                "ExternalRiskEstimate <= 55 & PercentTradesNeverDelq <= 75 & "
                "MaxDelq2PublicRecLast12M <= 4 & NetFractionRevolvingBurden >= 60"
            ),
            "fn": lambda d: (
                (d["ExternalRiskEstimate"] <= 55)
                & (d["PercentTradesNeverDelq"] <= 75)
                & (d["MaxDelq2PublicRecLast12M"] <= 4)
                & (d["NetFractionRevolvingBurden"] >= 60)
            ),
        },
    }

    splits = {
        "full_clean": (clean_features, clean_y),
        "train": (X_train_raw, y_train),
        "val": (X_val_raw, y_val),
        "test": (X_test_raw, y_test),
    }

    summary = {}
    for cond_name, spec in conditions.items():
        split_stats = {}
        for split_name, (df_split, y_split) in splits.items():
            mask = spec["fn"](df_split).to_numpy(dtype=bool)
            n_total = int(mask.sum())
            n_good = int((y_split[mask] == 1).sum()) if n_total > 0 else 0
            n_bad = int((y_split[mask] == 0).sum()) if n_total > 0 else 0
            split_stats[split_name] = {
                "count": n_total,
                "good_count": n_good,
                "bad_count": n_bad,
                "good_rate": round(n_good / n_total, 4) if n_total > 0 else None,
                "bad_rate": round(n_bad / n_total, 4) if n_total > 0 else None,
            }
        summary[cond_name] = {
            "rule": spec["rule"],
            "splits": split_stats,
        }

    # Inspect the Good training profiles inside P3 core high-risk pool
    p3_mask_train = conditions["p3_core_high_risk_pool"]["fn"](X_train_raw).to_numpy(dtype=bool)
    good_pos_indices = np.where(p3_mask_train & (y_train == 1))[0]
    tracked_cols = [
        "ExternalRiskEstimate",
        "PercentTradesNeverDelq",
        "MaxDelq2PublicRecLast12M",
        "NetFractionRevolvingBurden",
        "MSinceMostRecentDelq",
        "NumTrades60Ever2DerogPubRec",
        "NumTrades90Ever2DerogPubRec",
    ]
    p3_core_train_good_examples = []
    for pos_idx in good_pos_indices:
        row = X_train_raw.iloc[int(pos_idx)]
        entry = {"train_idx": int(pos_idx)}
        for col in tracked_cols:
            entry[col] = float(row[col])
        p3_core_train_good_examples.append(entry)

    return {
        "conditions": summary,
        "p3_core_train_good_examples": p3_core_train_good_examples,
    }


def load_and_preprocess_heloc(
    csv_path="data/heloc_dataset_v1.csv",
    train_ratio=0.70,
    val_ratio=0.15,
    test_ratio=0.15,
    random_state=0,
    return_audit=False,
):
    """Clean special bureau codes, split stratified 70/15/15 and min-max scale to [0, 1]^23."""
    df = pd.read_csv(csv_path)
    feature_names = [c for c in df.columns if c != "RiskPerformance"]

    # target: 1 for Good, 0 for Bad
    y = (df["RiskPerformance"] == "Good").astype(int).values

    # drop rows containing -9 (missing bureau record)
    features_df = df[feature_names].copy()
    any_minus_9 = (features_df == -9).any(axis=1)
    n_removed = int(any_minus_9.sum())
    print(f"Removed {n_removed} records containing -9.")

    clean_features = features_df[~any_minus_9].copy()
    clean_y = y[~any_minus_9]
    print(f"Remaining valid records: {len(clean_features)} (Good: {clean_y.sum()}, Bad: {len(clean_y) - clean_y.sum()})")

    # stratified 70/15/15 split
    val_test_size = val_ratio + test_ratio
    X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
        clean_features,
        clean_y,
        test_size=val_test_size,
        random_state=random_state,
        stratify=clean_y,
    )

    test_share_of_temp = test_ratio / val_test_size
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp_raw,
        y_temp,
        test_size=test_share_of_temp,
        random_state=random_state,
        stratify=y_temp,
    )

    print(f"Split sizes: train={len(X_train_raw)}, val={len(X_val_raw)}, test={len(X_test_raw)}")

    label_audit = audit_severe_delinquency_labels(
        clean_features=clean_features,
        clean_y=clean_y,
        X_train_raw=X_train_raw,
        y_train=y_train,
        X_val_raw=X_val_raw,
        y_val=y_val,
        X_test_raw=X_test_raw,
        y_test=y_test,
    )

    # impute -7, -8 and special code 9 using training statistics only
    imputation_policy = {
        "MSinceMostRecentDelq": "-7 mapped to training max (83.0, never delinquent upper bound, Good rate 60.2%); -8 mapped to training median (14.0)",
        "MSinceMostRecentInqexcl7days": "-8 mapped to training max (24.0, no usable inquiries upper bound, Good rate 83.0%); -7 mapped to training median (0.0, inquiry within last 7 days, Good rate 38.7% matching 0 months)",
        "NetFractionInstallBurden": "-8 mapped to 0.0 when NumInstallTradesWBalance == -8 (854 records with no active installment loan) and to training median (74.0) when NumInstallTradesWBalance >= 0 (2558 records with active installment loans but missing ratio denominator)",
        "NumInstallTradesWBalance": "-8 mapped to 0.0 (no active installment loan, 854 records, Good rate 54.1%)",
        "revolving_and_other_features": "-8 mapped to training median of valid values (>= 0); for revolving features (-8 Good rate 18.1%-20.1% vs 0-balance Good rate 51.0%-59.0%), median imputation avoids conflating missing revolving usability with zero utilization",
        "ordinal_delinquency_codes": "MaxDelq2PublicRecLast12M maps special code 9 (2 records, both 100% never delinquent with MaxDelqEver=8 and MSinceMostRecentDelq=-7) to 7.0 so the ordinal scale spans [0, 7]; codes 5 (unknown) and 6 (current with prior delinquency) remain in [0, 7] preserving empirical Good-rate monotonicity",
    }

    imputation_values = {}
    for col in feature_names:
        train_vals = X_train_raw[col].values
        if col == "MaxDelq2PublicRecLast12M":
            valid_vals = train_vals[(train_vals >= 0) & (train_vals <= 7)]
        else:
            valid_vals = train_vals[train_vals >= 0]
        med = float(np.median(valid_vals))
        col_max = float(np.max(valid_vals))

        if col == "MSinceMostRecentDelq":
            # -7 means no delinquency on file (mapped to train max); -8 is missing
            imputation_values[col] = {"-7": col_max, "-8": med, "default_median": med}
        elif col == "MSinceMostRecentInqexcl7days":
            # -8 means no historical inquiries (mapped to train max); -7 means <=7 days
            imputation_values[col] = {"-7": med, "-8": col_max, "default_median": med}
        elif col == "NetFractionInstallBurden":
            # -8 means zero burden only when NumInstallTradesWBalance is also -8
            imputation_values[col] = {
                "-7": med,
                "-8_no_install": 0.0,
                "-8_has_install": med,
                "default_median": med,
            }
        elif col == "NumInstallTradesWBalance":
            imputation_values[col] = {"-7": med, "-8": 0.0, "default_median": med}
        elif col == "MaxDelq2PublicRecLast12M":
            # code 9 ("unknown/no such value") maps to 7 ("current and never delinquent")
            imputation_values[col] = {"-7": med, "-8": med, "9": 7.0, "default_median": med}
        else:
            imputation_values[col] = {"-7": med, "-8": med, "default_median": med}

    def _apply_imputation(df_split):
        out = df_split.copy()
        # read raw NumInstallTradesWBalance before loop mutates it
        raw_num_inst = df_split["NumInstallTradesWBalance"].values
        for col in feature_names:
            rules = imputation_values[col]
            vals = out[col].values.astype(float, copy=True)
            if col == "NetFractionInstallBurden":
                mask_m8 = vals == -8
                no_inst = mask_m8 & (raw_num_inst == -8)
                has_inst = mask_m8 & (raw_num_inst != -8)
                vals[no_inst] = rules["-8_no_install"]
                vals[has_inst] = rules["-8_has_install"]
                vals[vals == -7] = rules["-7"]
                vals[vals < 0] = rules["default_median"]
            elif col == "MaxDelq2PublicRecLast12M":
                vals[vals == 9] = rules["9"]
                vals[vals == -7] = rules["-7"]
                vals[vals == -8] = rules["-8"]
                vals[vals < 0] = rules["default_median"]
            else:
                vals[vals == -7] = rules["-7"]
                vals[vals == -8] = rules["-8"]
                vals[vals < 0] = rules["default_median"]
            out[col] = vals
        return out

    X_train_imputed = _apply_imputation(X_train_raw)
    X_val_imputed = _apply_imputation(X_val_raw)
    X_test_imputed = _apply_imputation(X_test_raw)

    # min-max scaling fit on train only
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_val_scaled = scaler.transform(X_val_imputed)
    X_test_scaled = scaler.transform(X_test_imputed)

    # clip val and test to [0, 1]
    X_train_scaled = np.clip(X_train_scaled, 0.0, 1.0)
    X_val_scaled = np.clip(X_val_scaled, 0.0, 1.0)
    X_test_scaled = np.clip(X_test_scaled, 0.0, 1.0)

    scaler_params = {
        "feature_names": feature_names,
        "data_min_": scaler.data_min_.tolist(),
        "data_max_": scaler.data_max_.tolist(),
        "data_range_": scaler.data_range_.tolist(),
        "scale_": scaler.scale_.tolist(),
        "min_": scaler.min_.tolist(),
        "imputation_policy": imputation_policy,
        "imputation_values": imputation_values,
    }

    tensors = {
        "X_train": torch.tensor(X_train_scaled, dtype=torch.float32),
        "y_train": torch.tensor(y_train, dtype=torch.long),
        "X_val": torch.tensor(X_val_scaled, dtype=torch.float32),
        "y_val": torch.tensor(y_val, dtype=torch.long),
        "X_test": torch.tensor(X_test_scaled, dtype=torch.float32),
        "y_test": torch.tensor(y_test, dtype=torch.long),
        "X_train_raw": torch.tensor(X_train_imputed.values, dtype=torch.float32),
        "X_val_raw": torch.tensor(X_val_imputed.values, dtype=torch.float32),
        "X_test_raw": torch.tensor(X_test_imputed.values, dtype=torch.float32),
    }

    domain_meta = build_domain_metadata(feature_names)
    if return_audit:
        return tensors, scaler_params, domain_meta, label_audit
    return tensors, scaler_params, domain_meta


def unscale_to_original(x_normalized, scaler_params):
    """Map normalized [0, 1] feature vectors back to the original bureau scale."""
    scale = np.array(scaler_params["scale_"])
    min_bias = np.array(scaler_params["min_"])
    return (x_normalized - min_bias) / scale


def run_pipeline(data_dir="data"):
    """Run the full download, preprocessing, scaling and tensor serialization pipeline."""
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "heloc_dataset_v1.csv")
    download_heloc_dataset(csv_path)

    tensors, scaler_params, domain_meta, label_audit = load_and_preprocess_heloc(
        csv_path,
        return_audit=True,
    )

    for name in ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test", "X_train_raw", "X_val_raw", "X_test_raw"]:
        path = os.path.join(data_dir, f"{name}.pt")
        torch.save(tensors[name], path)
        print(f"Saved {name}.pt to {path} (shape: {list(tensors[name].shape)})")

    scaler_path = os.path.join(data_dir, "scaler_params.json")
    with open(scaler_path, "w") as f:
        json.dump(scaler_params, f, indent=2)
    print(f"Saved scaler parameters to {scaler_path}")

    meta_path = os.path.join(data_dir, "heloc_domain_meta.json")
    with open(meta_path, "w") as f:
        json.dump(domain_meta, f, indent=2)
    print(f"Saved domain metadata to {meta_path}")

    results_dir = os.path.join(os.path.dirname(os.path.abspath(data_dir)), "output", "results")
    os.makedirs(results_dir, exist_ok=True)
    audit_path = os.path.join(results_dir, "label_audit_delinquency.json")
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(label_audit, f, indent=2)
    print(f"Saved severe-delinquency label audit to {audit_path}")

    print("Preprocessing done.")
    return tensors, scaler_params, domain_meta


if __name__ == "__main__":
    run_pipeline()
