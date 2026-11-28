"""
Network Intrusion Detection System (NIDS) - Working Model
Group: Shaswat Kumar, Shaurya Singh, Sheetal Bohra, Shiristy Choudhary,
       Shivam Anand, Shivam Joshi, Shivam Prakash, Shivam Raj
Subject: Fundamentals of Machine Learning | Uttaranchal Institute of Technology

Pipeline: traffic-record generation -> preprocessing -> Random Forest training
          -> evaluation -> live detection demo (test cases).
Features follow the NSL-KDD / KDD'99 connection-record style.
Run:  python nids.py
Needs: pip install numpy pandas scikit-learn
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

rng = np.random.default_rng(42)
FEATURES = ["duration", "protocol", "src_bytes", "dst_bytes", "count", "srv_count",
            "serror_rate", "rerror_rate", "same_srv_rate", "diff_srv_rate", "failed_logins"]
CLASSES = ["Normal", "DoS", "Probe", "R2L"]  # R2L = remote-to-local (brute force)


def make_traffic(n_per_class=2500):
    """Generate labelled connection records for each traffic class."""
    rows = []
    for _ in range(n_per_class):
        # Normal: web / DNS / file traffic
        rows.append([rng.exponential(6), rng.choice([0, 1], p=[.8, .2]), rng.lognormal(6, 1.5),
                     rng.lognormal(7, 1.5), rng.poisson(9), rng.poisson(9), rng.beta(1, 40),
                     rng.beta(1, 40), rng.beta(18, 2), rng.beta(1, 20), 0, 0])
        # DoS: SYN flood - huge connection count, high SYN-error rate, no payload
        rows.append([0, 0, rng.poisson(5), 0, min(511, rng.poisson(280)), min(511, rng.poisson(280)),
                     rng.beta(30, 2), rng.beta(1, 30), rng.beta(30, 1), rng.beta(1, 30), 0, 1])
        # Probe: port scan - many services, high reject rate, tiny packets
        rows.append([0, rng.choice([0, 2], p=[.8, .2]), rng.poisson(20), rng.poisson(5), rng.poisson(60),
                     rng.poisson(6), rng.beta(5, 8), rng.beta(8, 4), rng.beta(2, 12), rng.beta(10, 3), 0, 2])
        # R2L: password guessing - repeated failed logins on one service
        rows.append([rng.exponential(25), 0, rng.lognormal(5, .8), rng.lognormal(5.5, .8),
                     rng.poisson(4), rng.poisson(4), rng.beta(1, 30), rng.beta(2, 20),
                     rng.beta(15, 2), rng.beta(1, 25), 1 + rng.poisson(3), 3])
    df = pd.DataFrame(rows, columns=FEATURES + ["label"])
    # real traffic is messy: 3% label noise + feature noise
    flip = rng.random(len(df)) < 0.03
    df.loc[flip, "label"] = rng.integers(0, 4, flip.sum())
    return df.sample(frac=1, random_state=1).reset_index(drop=True)


def main():
    print("=" * 60, "\n NETWORK INTRUSION DETECTION SYSTEM - WORKING MODEL\n", "=" * 60)
    df = make_traffic()
    print(f"\n[1] Dataset: {len(df)} records, {len(FEATURES)} features")
    print(df["label"].map(dict(enumerate(CLASSES))).value_counts().to_string())

    X, y = df[FEATURES], df["label"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=7)
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

    print("\n[2] Model comparison (accuracy on unseen test set)")
    models = {"Naive Bayes": GaussianNB(),
              "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=1),
              "Random Forest": RandomForestClassifier(n_estimators=150, random_state=1, n_jobs=-1)}
    for name, m in models.items():
        m.fit(Xtr_s, ytr)
        print(f"    {name:<14}: {accuracy_score(yte, m.predict(Xte_s)) * 100:.2f}%")

    rf = models["Random Forest"]
    pred = rf.predict(Xte_s)
    print("\n[3] Random Forest - confusion matrix (rows = actual, cols = predicted)")
    print(pd.DataFrame(confusion_matrix(yte, pred), index=CLASSES, columns=CLASSES).to_string())
    print("\n[4] Classification report")
    print(classification_report(yte, pred, target_names=CLASSES, digits=3))
    imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print("[5] Top features:\n" + imp.head(5).round(3).to_string())

    # ---- Live detection demo: hand-crafted test cases ----
    print("\n[6] LIVE DETECTION - TEST CASES")
    cases = [
        ("TC1 Normal web browsing",     [4.2, 0, 520, 8400, 8, 8, 0.01, 0.0, 0.95, 0.02, 0], "Normal"),
        ("TC2 SYN flood attack",        [0, 0, 0, 0, 480, 480, 0.97, 0.0, 1.0, 0.0, 0],      "DoS"),
        ("TC3 Port scan",               [0, 0, 24, 4, 70, 6, 0.40, 0.65, 0.08, 0.90, 0],     "Probe"),
        ("TC4 SSH brute-force login",   [30, 0, 190, 260, 4, 4, 0.02, 0.10, 0.92, 0.03, 5],  "R2L"),
        ("TC5 Normal DNS (UDP) lookup", [0.3, 1, 64, 180, 6, 6, 0.0, 0.0, 0.90, 0.05, 0],    "Normal"),
    ]
    ok = 0
    for name, rec, expected in cases:
        p = rf.predict(scaler.transform(pd.DataFrame([rec], columns=FEATURES)))[0]
        conf = rf.predict_proba(scaler.transform(pd.DataFrame([rec], columns=FEATURES))).max()
        got = CLASSES[p]
        ok += got == expected
        status = "ALERT !" if got != "Normal" else "allow  "
        print(f"    {name:<30} -> {got:<7} ({conf * 100:5.1f}%)  [{status}]  expected={expected:<6} "
              f"{'PASS' if got == expected else 'FAIL'}")
    print(f"\n    Test cases passed: {ok}/{len(cases)}")


if __name__ == "__main__":
    main()
