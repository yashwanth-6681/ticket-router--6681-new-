"""Prepare English customer support tickets into stratified train/val/test CSVs."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

DEFAULT_PARAMS_PATH = Path("params.yaml")
PREPARED_DIR = Path("data/prepared")
REFERENCE_PATH = Path("reference_monitoring.csv")


def load_params(path: Path = DEFAULT_PARAMS_PATH) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def clean_text(value: object) -> str:
    """Normalize whitespace and strip stray control characters."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).replace("\r", " ").replace("\n", " ").strip()
    return re.sub(r"\s+", " ", text)


def _load_raw_dataset(dataset_name: str, language: str) -> pd.DataFrame:
    """Load customer-support tickets from Hugging Face datasets."""
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split="train")
    df = ds.to_pandas()

    if "language" in df.columns and language:
        df = df[df["language"].astype(str).str.lower() == language.lower()].copy()

    subject_col = "subject" if "subject" in df.columns else None
    body_col = "body" if "body" in df.columns else "text"
    label_col = "queue" if "queue" in df.columns else "label"

    subjects = df[subject_col].map(clean_text) if subject_col else ""
    bodies = df[body_col].map(clean_text)
    df["text"] = (
        (subjects + " " + bodies).str.strip() if subject_col else bodies
    )
    df["label"] = df[label_col].map(clean_text)
    return df[["text", "label"]]


def _build_synthetic_fallback(queues: list[str], seed: int) -> pd.DataFrame:
    """Create a balanced synthetic dataset when offline or Hugging Face is unavailable."""
    templates: dict[str, list[str]] = {
        "Technical Support": [
            "Cannot log in to my account after password reset error 500",
            "App crashes whenever I upload a PDF attachment on mobile",
            "Two factor authentication code is not arriving on my phone",
            "Dashboard fails to load showing network timeout message",
            "API integration returns unauthorized token error on production",
            "Browser screen freezes on settings page after latest update",
            "Unable to sync calendar events between desktop and web app",
            "Software installation stopped halfway with missing DLL error",
        ],
        "Customer Service": [
            "Need help updating my contact phone number and mailing address",
            "Please escalate my open case I have been waiting three days",
            "Thank you for the quick support I want to leave positive feedback",
            "Looking to speak with a support manager regarding service hours",
            "Wrong name appears on my welcome email and support profile",
            "Can an agent call me back tomorrow morning to explain my plan",
            "Received duplicate notifications for the same resolved inquiry",
            "Checking current status of my previous complaint ticket number",
        ],
        "Billing and Payments": [
            "My credit card was charged twice for this month subscription",
            "Need a corrected PDF invoice with our company GST tax number",
            "Payment failed during checkout even though funds are available",
            "Please cancel auto renewal before the next billing cycle starts",
            "Unexpected late fee appeared on my latest monthly statement",
            "How do I switch my payment method to a new debit card",
            "Overcharged after downgrading from enterprise to starter plan",
            "Annual renewal discount coupon was not applied to my invoice",
        ],
        "Product Support": [
            "How do I export monthly analytics reports to CSV format",
            "Looking for setup guide to configure automated routing rules",
            "Does your pro plan support custom webhooks and role permissions",
            "Feature comparison between team workspace and enterprise tier",
            "Unable to locate bulk import option inside admin settings",
            "Can we customize email templates sent to our external clients",
            "Documentation for setting up single sign on with SAML provider",
            "Need clarification on storage limits and retention policies",
        ],
        "IT Support": [
            "Corporate VPN disconnects every five minutes on Windows laptop",
            "Requesting laptop software license approval for new team member",
            "Office wifi certificate expired cannot connect to internal network",
            "Active directory password locked after multiple failed logins",
            "Shared drive permissions denied for finance folder access",
            "Email client Outlook cannot connect to Exchange server today",
            "Printer on third floor shows offline status in Windows queue",
            "Security patch update failed to restart workstation properly",
        ],
        "Returns and Exchanges": [
            "Want to return damaged headphones received in yesterday delivery",
            "Order arrived with wrong size shirt please send replacement",
            "Requesting prepaid return shipping label for defective keyboard",
            "Status check on refund for returned laptop sent last week",
            "Package seal was broken and charger accessory was missing inside",
            "Can I exchange unopened monitor for a larger twenty seven inch model",
            "Return portal says my order number is ineligible within seven days",
            "Item stopped working two days after delivery need full refund",
        ],
    }

    import random

    rng = random.Random(seed)
    suffixes = [
        "please assist urgently",
        "need resolution today",
        "kindly check and confirm",
        "attached screenshot for reference",
        "happening since this morning",
        "thanks in advance for help",
        "affecting our team workflow",
        "can you update me soon",
        "tried restarting already",
        "still seeing the same issue",
    ]
    prefixes = [
        "Hello team",
        "Urgent request",
        "Hi support",
        "Need help",
        "Following up",
        "Quick question",
        "",
    ]

    rows: list[dict[str, str]] = []
    for queue in queues:
        base_list = templates.get(
            queue, [f"Support ticket regarding {queue.lower()} issue"]
        )
        for i in range(120):
            base = base_list[i % len(base_list)]
            prefix = rng.choice(prefixes)
            suffix = rng.choice(suffixes)
            ref_tag = f"ref {rng.randint(1000, 9999)}" if i % 3 == 0 else ""
            text = clean_text(f"{prefix} {base} {suffix} {ref_tag}")
            rows.append({"text": text, "label": queue})

    df = pd.DataFrame(rows)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def build_reference_monitoring(train_df: pd.DataFrame) -> pd.DataFrame:
    """Create privacy-conscious monitoring baseline (no raw ticket text)."""
    return pd.DataFrame(
        {
            "text_length": train_df["text"].str.len(),
            "word_count": train_df["text"].str.split().str.len(),
            "queue": train_df["label"],
        }
    )


def prepare_data(
    params_path: Path = DEFAULT_PARAMS_PATH,
    allow_synthetic_fallback: bool = True,
) -> dict[str, int]:
    params = load_params(params_path)
    data_cfg = params["data"]
    seed = int(data_cfg["random_seed"])
    min_len = int(data_cfg.get("min_text_length", 10))
    queues = list(data_cfg["queues"])
    test_size = float(data_cfg["test_size"])
    val_size = float(data_cfg.get("val_size", 0.1))

    source = "huggingface"
    try:
        df = _load_raw_dataset(data_cfg["dataset_name"], data_cfg.get("language", "en"))
        if queues:
            filtered = df[df["label"].isin(queues)].copy()
            if filtered["label"].nunique() >= min(len(queues), 2):
                df = filtered
            else:
                top_queues = df["label"].value_counts().head(data_cfg["num_queues"]).index
                df = df[df["label"].isin(top_queues)].copy()
    except Exception as exc:
        if not allow_synthetic_fallback:
            raise
        print(f"Warning: could not download dataset ({exc}); using synthetic fallback.")
        df = _build_synthetic_fallback(queues, seed)
        source = "synthetic_fallback"

    df["text"] = df["text"].map(clean_text)
    df["label"] = df["label"].map(clean_text)
    df = df[(df["text"].str.len() >= min_len) & (df["label"] != "")]
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df["label"],
    )
    adjusted_val = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=adjusted_val,
        random_state=seed,
        stratify=train_val_df["label"],
    )

    PREPARED_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(PREPARED_DIR / "train.csv", index=False)
    val_df.to_csv(PREPARED_DIR / "val.csv", index=False)
    test_df.to_csv(PREPARED_DIR / "test.csv", index=False)

    ref_df = build_reference_monitoring(train_df)
    ref_df.to_csv(REFERENCE_PATH, index=False)

    summary = {
        "source": source,
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "num_classes": int(df["label"].nunique()),
    }
    print("Prepared dataset:", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare TicketRouter dataset splits.")
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS_PATH)
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Fail instead of generating synthetic fallback data if download fails.",
    )
    args = parser.parse_args()
    prepare_data(args.params, allow_synthetic_fallback=not args.no_fallback)


if __name__ == "__main__":
    main()
