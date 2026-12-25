import random
import time
import statistics
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from pymongo import MongoClient
from bson.son import SON


# =====================================================
# 1. EXPERIMENT SETTINGS
# =====================================================

client = MongoClient("mongodb://localhost:27017")
db = client["student_db"]

SCALE_SIZES = [10_000, 100_000, 1_000_000]

REPEATS = 30
BATCH_SIZE = 10_000

OUT = Path("scalability_results")
OUT.mkdir(exist_ok=True)

source = db["students"]

if source.count_documents({}) == 0:
    raise ValueError(
        "Original students collection is empty. "
        "Import your CSV first."
    )

print("Original dataset:",
      source.count_documents({}), "documents")


# =====================================================
# 2. INDEX CONFIGURATIONS
# =====================================================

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


# =====================================================
# 3. Q3 COMBINED QUERY
# =====================================================

QUERY = {
    "GradeClass": 1,
    "GPA": {"$gte": 3.0}
}


# =====================================================
# 4. BUILD SYNTHETIC DATASETS
# =====================================================

def build_synthetic_collection(n):

    name = f"students_scale_{n}"

    print(f"\nBuilding {name}...")

    collection = db[name]

    collection.drop()

    base = list(
        source.find(
            {},
            {"GPA": 1, "GradeClass": 1, "_id": 0}
        )
    )

    if not base:
        raise ValueError("No valid source records found.")

    rng = random.Random(42)

    batch = []

    for i in range(n):

        pair = rng.choice(base)

        batch.append({
            "StudentID": i,
            "GPA": pair["GPA"],
            "GradeClass": pair["GradeClass"]
        })

        if len(batch) >= BATCH_SIZE:

            collection.insert_many(batch)

            batch = []

            if (i + 1) % 100_000 == 0:
                print(f"Inserted {i + 1:,} documents")

    if batch:
        collection.insert_many(batch)

    print(
        "Completed:",
        collection.count_documents({}),
        "documents"
    )

    return name


# =====================================================
# 5. MEASURE QUERY EXECUTION TIME
# =====================================================

def timed_query(collection, hint):

    cursor = collection.find(QUERY)

    cursor = cursor.hint(hint)

    start = time.perf_counter()

    count = 0

    for document in cursor:
        count += 1

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    return elapsed, count


# =====================================================
# 6. EXTRACT EXECUTION PLAN
# =====================================================

def get_plan_stages(node):

    stages = []

    if isinstance(node, dict):

        if "stage" in node:
            stages.append(node["stage"])

        for value in node.values():
            if isinstance(value, (dict, list)):
                stages.extend(get_plan_stages(value))

    elif isinstance(node, list):

        for item in node:
            stages.extend(get_plan_stages(item))

    return stages


# =====================================================
# 7. RUN ONE CONFIGURATION
# =====================================================

def run_configuration(coll_name, config_name, keys, n):

    collection = db[coll_name]

    collection.drop_indexes()

    if keys:

        index_name = collection.create_index(keys)

        hint = SON(keys)

    else:

        index_name = "_id_"

        hint = SON([("$natural", 1)])

    client.admin.command("fsync")

    index_stats = db.command(
        "collStats", coll_name
    )

    index_size = (
        index_stats["indexSizes"].get(index_name, 0)
        / 1024
    )

    print("\n", config_name)

    # Warm-up
    timed_query(collection, hint)

    wall_times = []
    result_count = None

    # 30 timed repetitions
    for i in range(REPEATS):

        elapsed, count = timed_query(
            collection, hint
        )

        wall_times.append(elapsed)

        if result_count is None:
            result_count = count
        elif result_count != count:
            raise RuntimeError(
                "Query result counts changed between runs."
            )

    # Obtain MongoDB execution statistics
    command = SON([
        ("explain", SON([
            ("find", coll_name),
            ("filter", QUERY),
            ("hint", hint)
        ])),
        ("verbosity", "executionStats")
    ])

    explanation = db.command(command)

    stats = explanation["executionStats"]

    winning_plan = (
        explanation["queryPlanner"]["winningPlan"]
    )

    stages = get_plan_stages(winning_plan)

    row = {

        "dataset_size": n,

        "config": config_name,

        "wall_ms_mean": statistics.mean(wall_times),

        "wall_ms_sd": statistics.stdev(wall_times),

        "docs_examined": stats["totalDocsExamined"],

        "keys_examined": stats["totalKeysExamined"],

        "n_returned": stats["nReturned"],

        "plan": " > ".join(dict.fromkeys(stages)),

        "index_size_kb": round(index_size, 2)
    }

    print(
        f"Time: {row['wall_ms_mean']:.3f} ms | "
        f"Docs: {row['docs_examined']:,} | "
        f"Keys: {row['keys_examined']:,} | "
        f"Index: {row['index_size_kb']:.2f} KB"
    )

    return row


# =====================================================
# 8. RUN SCALABILITY EXPERIMENT
# =====================================================

all_results = []

for n in SCALE_SIZES:

    coll_name = build_synthetic_collection(n)

    print("\n====================================")
    print(f"SCALABILITY TEST: {n:,} DOCUMENTS")
    print("====================================")

    for config_name, keys in CONFIGS.items():

        result = run_configuration(
            coll_name,
            config_name,
            keys,
            n
        )

        all_results.append(result)

    print(f"\nCompleted {n:,} documents.")


# =====================================================
# 9. SAVE RESULTS
# =====================================================

df = pd.DataFrame(all_results)

df.to_csv(
    OUT / "scalability_results.csv",
    index=False
)

print("\nScalability results saved.")

print(
    df[
        [
            "dataset_size",
            "config",
            "wall_ms_mean",
            "wall_ms_sd",
            "docs_examined",
            "keys_examined",
            "index_size_kb"
        ]
    ].round(3).to_string(index=False)
)


# =====================================================
# 10. GENERATE SCALABILITY CHART
# =====================================================

plt.figure(figsize=(11, 6))

for config, group in df.groupby("config"):

    group = group.sort_values("dataset_size")

    plt.plot(
        group["dataset_size"],
        group["wall_ms_mean"],
        marker="o",
        label=config
    )

plt.xscale("log")

plt.yscale("log")

plt.xlabel("Number of Documents")

plt.ylabel("Mean Query Execution Time (ms)")

plt.title(
    "Scalability Comparison of MongoDB Index Configurations"
)

plt.legend()

plt.grid(True, which="both", linestyle="--", alpha=0.4)

plt.tight_layout()

plt.savefig(
    OUT / "scalability_execution_time.png",
    dpi=200
)

plt.show()


# =====================================================
# 11. DOCUMENTS EXAMINED CHART
# =====================================================

plt.figure(figsize=(11, 6))

for config, group in df.groupby("config"):

    group = group.sort_values("dataset_size")

    plt.plot(
        group["dataset_size"],
        group["docs_examined"],
        marker="o",
        label=config
    )

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Number of Documents")
plt.ylabel("Documents Examined")

plt.title(
    "Documents Examined Across Dataset Sizes"
)

plt.legend()
plt.grid(True, which="both", linestyle="--", alpha=0.4)

plt.tight_layout()

plt.savefig(
    OUT / "scalability_documents_examined.png",
    dpi=200
)

plt.show()


print("\nSCALABILITY EXPERIMENT COMPLETED!")
