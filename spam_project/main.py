# ============================================================
#   EMAIL/SMS SPAM CLASSIFICATION USING BIG DATA ML TOOLS
#   Tech Stack: Python + PySpark (Local Mode) + Spark MLlib
#   Author: 3rd Year Engineering Mini Project
# ============================================================

import os
import re
import warnings
warnings.filterwarnings("ignore")

# ── PySpark Core ──────────────────────────────────────────────
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, IntegerType

# ── PySpark ML Pipeline ───────────────────────────────────────
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    Tokenizer,
    StopWordsRemover,
    HashingTF,
    IDF,
    StringIndexer
)
from pyspark.ml.classification import NaiveBayes, LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# ── Similarity / Link Analysis ────────────────────────────────
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

# ─────────────────────────────────────────────────────────────
# SECTION 0 ─ SPARK SESSION (Local Mode, no Hadoop needed)
# ─────────────────────────────────────────────────────────────
def create_spark_session():
    spark = (
        SparkSession.builder
        .appName("SpamClassification")
        .master("local[*]")               # uses all CPU cores locally
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


# ─────────────────────────────────────────────────────────────
# SECTION 1 ─ LOAD DATASET
# ─────────────────────────────────────────────────────────────
def load_dataset(spark, path="data/spam.csv"):
    """
    Load the SMS Spam Collection dataset.
    The CSV has two useful columns: 'v1' (ham/spam) and 'v2' (message text).
    Some versions have extra empty columns – we drop those.
    """
    print("\n" + "="*60)
    print("  STEP 1 : LOADING DATASET")
    print("="*60)

    df = spark.read.csv(
        path,
        header=True,
        inferSchema=True,
        encoding="ISO-8859-1"       # PySpark requires ISO-8859-1, not "latin-1"
    )

    # Keep only the label and text columns; rename them
    df = df.select(
        F.col("v1").alias("label_str"),
        F.col("v2").alias("text")
    )

    df = df.dropna(subset=["label_str", "text"])

    total = df.count()
    spam_count  = df.filter(F.col("label_str") == "spam").count()
    ham_count   = df.filter(F.col("label_str") == "ham").count()

    print(f"  ✔ Dataset loaded successfully")
    print(f"  ✔ Total messages : {total}")
    print(f"  ✔ Spam messages  : {spam_count}")
    print(f"  ✔ Ham  messages  : {ham_count}")
    df.show(5, truncate=60)
    return df


# ─────────────────────────────────────────────────────────────
# SECTION 2 ─ PREPROCESSING
# ─────────────────────────────────────────────────────────────
def clean_text(text):
    """UDF: lowercase + remove punctuation/digits."""
    if text is None:
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)   # keep only letters + spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text

def preprocess(df):
    print("\n" + "="*60)
    print("  STEP 2 : PREPROCESSING TEXT")
    print("="*60)

    clean_udf = F.udf(clean_text, StringType())
    df = df.withColumn("clean_text", clean_udf(F.col("text")))

    print("  ✔ Lowercase applied")
    print("  ✔ Punctuation & digits removed")
    df.select("text", "clean_text").show(5, truncate=70)
    return df


# ─────────────────────────────────────────────────────────────
# SECTION 3 ─ FEATURE ENGINEERING (Tokenize → Stopwords → TF-IDF)
# ─────────────────────────────────────────────────────────────
def build_pipeline(model_type="nb"):
    """
    Returns a Spark ML Pipeline:
      StringIndexer → Tokenizer → StopWordsRemover → HashingTF → IDF → Classifier
    model_type: 'nb' = Naive Bayes | 'lr' = Logistic Regression
    """
    label_indexer   = StringIndexer(inputCol="label_str", outputCol="label")
    tokenizer       = Tokenizer(inputCol="clean_text", outputCol="tokens")
    stopword_remove = StopWordsRemover(inputCol="tokens", outputCol="filtered_tokens")
    hashing_tf      = HashingTF(inputCol="filtered_tokens", outputCol="raw_features", numFeatures=10000)
    idf             = IDF(inputCol="raw_features", outputCol="features", minDocFreq=2)

    if model_type == "nb":
        classifier = NaiveBayes(featuresCol="features", labelCol="label", smoothing=1.0)
    else:
        classifier = LogisticRegression(
            featuresCol="features", labelCol="label",
            maxIter=20, regParam=0.01
        )

    pipeline = Pipeline(stages=[
        label_indexer,
        tokenizer,
        stopword_remove,
        hashing_tf,
        idf,
        classifier
    ])
    return pipeline


# ─────────────────────────────────────────────────────────────
# SECTION 4 ─ TRAIN / TEST SPLIT + TRAINING
# ─────────────────────────────────────────────────────────────
def train_model(df, model_type="nb"):
    label_name = "Naive Bayes" if model_type == "nb" else "Logistic Regression"
    print("\n" + "="*60)
    print(f"  STEP 3 : TRAINING MODEL ─ {label_name}")
    print("="*60)

    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
    print(f"  ✔ Train size : {train_df.count()}")
    print(f"  ✔ Test  size : {test_df.count()}")

    pipeline = build_pipeline(model_type)
    print(f"  ⏳ Training {label_name} …")
    model = pipeline.fit(train_df)
    print(f"  ✔ Training complete")

    return model, test_df


# ─────────────────────────────────────────────────────────────
# SECTION 5 ─ EVALUATION
# ─────────────────────────────────────────────────────────────
def evaluate_model(model, test_df, model_name="Naive Bayes"):
    print("\n" + "="*60)
    print(f"  STEP 4 : EVALUATING ─ {model_name}")
    print("="*60)

    predictions = model.transform(test_df)

    # Show sample predictions
    print("\n  Sample Predictions (text | actual | predicted):")
    print("  " + "-"*70)
    predictions.select(
        F.col("text"),
        F.col("label_str").alias("actual"),
        F.when(F.col("prediction") == 1.0, "spam").otherwise("ham").alias("predicted")
    ).show(10, truncate=60)

    evaluator = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction"
    )

    metrics = {}
    for metric in ["accuracy", "weightedPrecision", "weightedRecall", "f1"]:
        evaluator.setMetricName(metric)
        metrics[metric] = round(evaluator.evaluate(predictions), 4)

    print(f"\n  ┌─────────────────────────────────┐")
    print(f"  │   {model_name:^29} │")
    print(f"  ├─────────────────────────────────┤")
    print(f"  │  Accuracy  : {metrics['accuracy']:<20}│")
    print(f"  │  Precision : {metrics['weightedPrecision']:<20}│")
    print(f"  │  Recall    : {metrics['weightedRecall']:<20}│")
    print(f"  │  F1 Score  : {metrics['f1']:<20}│")
    print(f"  └─────────────────────────────────┘")

    return predictions, metrics


# ─────────────────────────────────────────────────────────────
# SECTION 6 ─ LINK ANALYSIS (Spam Similarity Grouping)
# ─────────────────────────────────────────────────────────────
def link_analysis(predictions):
    """
    Simple Link / Similarity Analysis:
      1. Take predicted-spam messages.
      2. Compute TF-IDF cosine similarity between them.
      3. Group messages that are highly similar (threshold = 0.3).
      4. Print the groups — similar to how spam campaigns are detected.
    No GraphFrames or heavy libraries needed.
    """
    print("\n" + "="*60)
    print("  STEP 5 : LINK ANALYSIS (Spam Message Similarity Groups)")
    print("="*60)
    print("  Concept: Spam messages from the same 'campaign' tend to")
    print("  share similar words. We group them using cosine similarity.")
    print()

    # Collect predicted spam messages into Pandas (small subset)
    spam_pd = (
        predictions
        .filter(F.col("prediction") == 1.0)   # predicted spam
        .select("text")
        .limit(30)                              # analyse top 30 for speed
        .toPandas()
    )

    if spam_pd.empty or len(spam_pd) < 2:
        print("  ⚠ Not enough spam messages for analysis.")
        return

    messages = spam_pd["text"].tolist()

    # TF-IDF on spam messages
    vectorizer  = TfidfVectorizer(stop_words="english", max_features=500)
    tfidf_matrix = vectorizer.fit_transform(messages)

    # Cosine Similarity Matrix
    sim_matrix  = cosine_similarity(tfidf_matrix)
    THRESHOLD   = 0.30

    visited = set()
    groups  = []

    for i in range(len(messages)):
        if i in visited:
            continue
        group = [i]
        visited.add(i)
        for j in range(i + 1, len(messages)):
            if j not in visited and sim_matrix[i][j] >= THRESHOLD:
                group.append(j)
                visited.add(j)
        if len(group) > 1:
            groups.append(group)

    if not groups:
        print("  ℹ No highly similar spam groups found at threshold 0.30.")
        print("  (This is normal – real spam datasets have more duplicates.)")
    else:
        print(f"  ✔ Found {len(groups)} spam similarity group(s):\n")
        for idx, grp in enumerate(groups, 1):
            print(f"  ── Group {idx} ({len(grp)} messages) ──")
            for msg_idx in grp:
                snippet = messages[msg_idx][:80].replace("\n", " ")
                print(f"     [{msg_idx+1}] {snippet}...")
            print()

    # Bonus: Top-5 most similar spam pairs
    print("  Top 5 Most Similar Spam Message Pairs:")
    print("  " + "-"*60)
    pairs = []
    for i in range(len(messages)):
        for j in range(i + 1, len(messages)):
            pairs.append((sim_matrix[i][j], i, j))
    pairs.sort(reverse=True)

    for score, i, j in pairs[:5]:
        print(f"  Similarity: {score:.3f}")
        print(f"    MSG A: {messages[i][:65]}...")
        print(f"    MSG B: {messages[j][:65]}...")
        print()


# ─────────────────────────────────────────────────────────────
# SECTION 7 ─ COMPARE BOTH MODELS
# ─────────────────────────────────────────────────────────────
def compare_models(metrics_nb, metrics_lr):
    print("\n" + "="*60)
    print("  MODEL COMPARISON SUMMARY")
    print("="*60)
    print(f"  {'Metric':<20} {'Naive Bayes':>15} {'Logistic Reg':>15}")
    print("  " + "-"*52)
    for key in ["accuracy", "weightedPrecision", "weightedRecall", "f1"]:
        label = key.replace("weighted","").capitalize()
        print(f"  {label:<20} {metrics_nb[key]:>15.4f} {metrics_lr[key]:>15.4f}")
    print()
    best = "Naive Bayes" if metrics_nb["f1"] >= metrics_lr["f1"] else "Logistic Regression"
    print(f"  🏆 Best model by F1 Score: {best}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    print("\n" + "★"*60)
    print("   SMS/EMAIL SPAM CLASSIFICATION ─ PySpark MLlib")
    print("   Big Data Analytics Mini Project")
    print("★"*60)

    # ── Sanity check ──────────────────────────────────────────
    dataset_path = "data/spam.csv"
    if not os.path.exists(dataset_path):
        print(f"\n  ❌ ERROR: Dataset not found at '{dataset_path}'")
        print("  Please follow the Dataset Setup instructions in README.")
        return

    # ── Spark Session ─────────────────────────────────────────
    spark = create_spark_session()
    print(f"\n  ✔ Spark Session started (version {spark.version})")

    # ── Load & Preprocess ─────────────────────────────────────
    df = load_dataset(spark, dataset_path)
    df = preprocess(df)

    # ── Naive Bayes ───────────────────────────────────────────
    nb_model, test_df_nb = train_model(df, model_type="nb")
    predictions_nb, metrics_nb = evaluate_model(nb_model, test_df_nb, "Naive Bayes")

    # ── Logistic Regression ───────────────────────────────────
    lr_model, test_df_lr = train_model(df, model_type="lr")
    predictions_lr, metrics_lr = evaluate_model(lr_model, test_df_lr, "Logistic Regression")

    # ── Model Comparison ──────────────────────────────────────
    compare_models(metrics_nb, metrics_lr)

    # ── Link Analysis on NB predictions ───────────────────────
    link_analysis(predictions_nb)

    # ── Custom Prediction Demo ────────────────────────────────
    print("="*60)
    print("  BONUS: PREDICT YOUR OWN MESSAGES")
    print("="*60)

    sample_messages = [
        "Congratulations! You've won a FREE iPhone. Click here now to claim!",
        "Hey, are we still meeting for lunch tomorrow at 1pm?",
        "URGENT: Your bank account has been suspended. Verify now: bit.ly/xyz",
        "Mom, can you please call me when you get home?",
        "Win £1000 cash! Text WIN to 87121. T&C apply. 18+ only."
    ]

    sample_pd  = pd.DataFrame({"label_str": ["ham"] * len(sample_messages),
                                "text": sample_messages})
    sample_spark = spark.createDataFrame(sample_pd)

    # Use the Naive Bayes model for demo
    sample_predictions = nb_model.transform(
        sample_spark.withColumn("clean_text",
            F.udf(clean_text, StringType())(F.col("text")))
    )

    print("\n  {'Message':<60} {'Prediction'}")
    print("  " + "-"*75)
    results = sample_predictions.select(
        "text",
        F.when(F.col("prediction") == 1.0, "🚨 SPAM").otherwise("✅ HAM").alias("result")
    ).collect()

    for row in results:
        print(f"  {row['text'][:60]:<62} {row['result']}")

    print("\n" + "★"*60)
    print("  ✔ PROJECT EXECUTION COMPLETE")
    print("★"*60 + "\n")

    spark.stop()


if __name__ == "__main__":
    main()
