import argparse
import random
import statistics
import time
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bson.son import SON
from pymongo import MongoClient


# ============================================================
# 1. EXPERIMENT SETTINGS
# ============================================================

MONGO_URI = "mongodb://localhost:27017"

DB_NAME = "student_db"
COLL = "students"

REPEATS = 30

OUT = Path("results")
OUT.mkdir(exist_ok=True)


# ============================================================
# 2. INDEX CONFIGURATIONS
# ============================================================

CONFIGS = {
    "C0_NoIndex": None,

    "C1_GPA": [
        ("GPA", 1)
    ],

    "C2_GradeClass": [
        ("GradeClass", 1)
    ],

    "C3_GradeClass_GPA": [
        ("GradeClass", 1),
        ("GPA", 1)
    ],

    "C4_GPA_GradeClass": [
        ("GPA", 1),
        ("GradeClass", 1)
    ]
}


# ============================================================
# 3. QUERY CONFIGURATIONS
# ============================================================

QUERIES = {

    "Q1_GPA_range": {
        "filter": {
            "GPA": {"$gt": 3.0}
        }
    },

    "Q2_GradeClass_eq": {
        "filter": {
            "GradeClass": 1
        }
    },

    "Q3_Combined": {
        "filter": {
            "GradeClass": 1,
            "GPA": {"$gte": 3.0}
        }
    },

    "Q4_Range_Sort": {
        "filter": {
            "GPA": {
                "$gte": 2.0,
                "$lt": 3.0
            }
        },
        "sort": [("GPA", -1)]
    },

    "Q5_Covered": {
        "filter": {
            "GPA": {"$gt": 3.0}
        },
        "projection": {
            "GPA": 1,
            "GradeClass": 1,
            "_id": 0
        }
    }
}


# ============================================================
# 4. IMPORT AND CLEAN DATASET
# ============================================================

def import_csv(db, csv_path):

    print("\nImporting dataset...")

    df = pd.read_csv(csv_path)

    print("Original records:", len(df))

    required = ["GPA", "GradeClass"]

    for col in required:
        if col not in df.columns:
            raise ValueError(
                f"Missing required column: {col}. "
                f"Available columns: {df.columns.tolist()}"
            )

    before = len(df)

    df = df.drop_duplicates()
    df = df.dropna(subset=required)

    df["GPA"] = pd.to_numeric(df["GPA"], errors="coerce")
    df["GradeClass"] = pd.to_numeric(
        df["GradeClass"], errors="coerce"
    )

    df = df.dropna(subset=required)

    df["GPA"] = df["GPA"].astype(float)
    df["GradeClass"] = df["GradeClass"].astype(int)

    print("Removed records:", before - len(df))
    print("Cleaned records:", len(df))

    collection = db[COLL]

    collection.drop()

    records = df.to_dict("records")

    if records:
        collection.insert_many(records)

    print("Successfully imported:",
          collection.count_documents({}), "documents")

    return len(df)


# ============================================================
# 5. EXPLAIN QUERY PLAN
# ============================================================

def plan_stages(node):

    if not isinstance(node, dict):
        return []

    if "queryPlan" in node:
        node = node["queryPlan"]

    stages = []

    if "stage" in node:
        stages.append(node["stage"])

    if "inputStage" in node:
        stages += plan_stages(node["inputStage"])

    for stage in node.get("inputStages", []):
        stages += plan_stages(stage)

    return stages


def explain_query(db, coll_name, query, hint):

    command = SON([
        ("find", coll_name),
        ("filter", query["filter"])
    ])

    if "sort" in query:
        command["sort"] = SON(query["sort"])

    if "projection" in query:
        command["projection"] = query["projection"]

    command["hint"] = SON(hint)

    result = db.command(
        SON([
            ("explain", command),
            ("verbosity", "executionStats")
        ])
    )

    return result["executionStats"], result["queryPlanner"]


# ============================================================
# 6. MEASURE QUERY EXECUTION TIME
# ============================================================

def timed_run(collection, query, hint):

    cursor = collection.find(
        query["filter"],
        query.get("projection")
    )

    if "sort" in query:
        cursor = cursor.sort(query["sort"])

    cursor = cursor.hint(hint)

    start = time.perf_counter()

    result_count = len(list(cursor))

    elapsed = (time.perf_counter() - start) * 1000

    return elapsed, result_count


# ============================================================
# 7. RUN ONE INDEX CONFIGURATION
# ============================================================

def run_config(db, coll_name, config_name, keys,
               dataset_label, n_docs):

    collection = db[coll_name]

    collection.drop_indexes()

    if keys:
        index_name = collection.create_index(keys)
        hint = keys
    else:
        index_name = "_id_"
        hint = [("$natural", 1)]

    db.client.admin.command("fsync")

    stats = db.command("collStats", coll_name)

    index_size = (
        stats["indexSizes"].get(index_name, 0) / 1024
    )

    rows = []

    print("\nConfiguration:", config_name)

    for query_name, query in QUERIES.items():

        # Warm-up execution (not recorded)
        timed_run(collection, query, hint)

        wall_times = []
        explain_times = []

        for _ in range(REPEATS):

            elapsed, count = timed_run(
                collection, query, hint
            )

            wall_times.append(elapsed)

            execution_stats, planner = explain_query(
                db, coll_name, query, hint
            )

            explain_times.append(
                execution_stats["executionTimeMillis"]
            )

        # Final execution statistics
        execution_stats, planner = explain_query(
            db, coll_name, query, hint
        )

        winning_plan = planner["winningPlan"]

        stages = plan_stages(winning_plan)

        row = {

            "dataset": dataset_label,

            "n_docs": n_docs,

            "config": config_name,

            "query": query_name,

            "wall_ms_mean": statistics.mean(wall_times),

            "wall_ms_sd": (
                statistics.stdev(wall_times)
                if len(wall_times) > 1 else 0
            ),

            "explain_ms_mean": statistics.mean(explain_times),

            "docs_examined":
                execution_stats["totalDocsExamined"],

            "keys_examined":
                execution_stats["totalKeysExamined"],

            "n_returned":
                execution_stats["nReturned"],

            "plan": " > ".join(stages),

            "index_size_kb": round(index_size, 2)
        }

        rows.append(row)

        print(
            f"{query_name:<20} "
            f"Time: {row['wall_ms_mean']:.3f} ms | "
            f"Docs: {row['docs_examined']} | "
            f"Keys: {row['keys_examined']} | "
            f"Plan: {row['plan']}"
        )

    return rows


# ============================================================
# 8. RUN ALL INDEX CONFIGURATIONS
# ============================================================

def run_experiment(db, coll_name, dataset_label):

    n_docs = db[coll_name].count_documents({})

    print("\n===================================")
    print(dataset_label, "-", n_docs, "documents")
    print("===================================")

    all_rows = []

    for config_name, keys in CONFIGS.items():

        rows = run_config(
            db,
            coll_name,
            config_name,
            keys,
            dataset_label,
            n_docs
        )

        all_rows.extend(rows)

    return all_rows


# ============================================================
# 9. VALIDATE RESULTS
# ============================================================

def check_results(df):

    print("\nChecking query result consistency...")

    counts = df.groupby(
        ["dataset", "query"]
    )["n_returned"].nunique()

    differences = counts[counts > 1]

    if differences.empty:

        print("VALIDATION PASSED:")
        print("All configurations returned identical counts.")

    else:

        print("WARNING: Different result counts detected:")
        print(differences)


# ============================================================
# 10. GENERATE CHARTS
# ============================================================

def make_charts(df):

    base = df[df["dataset"] == "original"]

    charts = [
        (
            "wall_ms_mean",
            "Mean Query Execution Time",
            "Time (ms)",
            "time_by_config.png"
        ),

        (
            "docs_examined",
            "Documents Examined",
            "Number of Documents",
            "docs_examined.png"
        ),

        (
            "keys_examined",
            "Index Keys Examined",
            "Number of Index Keys",
            "keys_examined.png"
        )
    ]

    for metric, title, ylabel, filename in charts:

        pivot = base.pivot(
            index="query",
            columns="config",
            values=metric
        )

        ax = pivot.plot.bar(figsize=(12, 6))

        ax.set_title(title)
        ax.set_xlabel("Query")
        ax.set_ylabel(ylabel)

        plt.xticks(rotation=20, ha="right")
        plt.legend(title="Index Configuration")

        plt.tight_layout()

        plt.savefig(
            OUT / filename,
            dpi=200
        )

        plt.close()

        print("Generated:", filename)


# ============================================================
# 11. MAIN PROGRAM
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv",
        required=True
    )

    args = parser.parse_args()

    client = MongoClient(
        MONGO_URI,
        serverSelectionTimeoutMS=5000
    )

    client.admin.command("ping")

    print("MongoDB version:",
          client.server_info()["version"])

    db = client[DB_NAME]

    # Import dataset
    import_csv(db, args.csv)

    # Run experiment
    rows = run_experiment(
        db,
        COLL,
        "original"
    )

    # Convert results to DataFrame
    df = pd.DataFrame(rows)

    # Save complete results
    df.to_csv(
        OUT / "all_results.csv",
        index=False
    )

    # Validate
    check_results(df)

    # Generate charts
    make_charts(df)

    # Generate summary table
    summary = df[
        [
            "config",
            "query",
            "wall_ms_mean",
            "wall_ms_sd",
            "explain_ms_mean",
            "docs_examined",
            "keys_examined",
            "n_returned",
            "plan",
            "index_size_kb"
        ]
    ].round(3)

    summary.to_csv(
        OUT / "summary_original.csv",
        index=False
    )

    print("\n===================================")
    print("EXPERIMENT COMPLETED SUCCESSFULLY")
    print("===================================")

    print("\nResults saved in:", OUT.resolve())

    print("\nSummary:")
    print(summary.to_string(index=False))

    client.close()


if __name__ == "__main__":
    main()

