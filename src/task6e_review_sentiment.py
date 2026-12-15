"""
TASK 6 (approach 5) - Sentiment analysis of customer reviews (unstructured text).

1. Remove spam reviews (unverified purchases) - Veracity.
2. Label reviews from the star rating: 4-5 stars = positive (1), 1-2 = negative (0).
3. Text pipeline: Tokenizer -> StopWordsRemover -> TF-IDF -> Logistic Regression.
4. Evaluate on a 20% hold-out set (accuracy, F1, AUC, confusion matrix).
5. Find what customers complain about (delivery, quality, price) and which
   products get the most negative reviews.

Run:  python src/task6e_review_sentiment.py
"""

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import HashingTF, IDF, StopWordsRemover, Tokenizer

from common import F, banner, get_spark, load_products, load_reviews, save_table

spark = get_spark("Task6e_Sentiment")
reviews = load_reviews(spark)

banner("Clean the reviews and create labels")
total = reviews.count()
genuine = reviews.filter(F.col("verified_purchase"))
print(f"Reviews: {total:,}   spam / unverified removed: {total - genuine.count():,}")
labelled = (genuine.filter(F.col("rating") != 3)
            .withColumn("label", (F.col("rating") >= 4).cast("double")))
labelled.groupBy("label").count().show()

train, test = labelled.randomSplit([0.8, 0.2], seed=42)
pipeline = Pipeline(stages=[
    Tokenizer(inputCol="review_text", outputCol="words"),
    StopWordsRemover(inputCol="words", outputCol="filtered"),
    HashingTF(inputCol="filtered", outputCol="tf", numFeatures=4096),
    IDF(inputCol="tf", outputCol="features"),
    LogisticRegression(maxIter=30, regParam=0.01),
])

banner("Train and evaluate the sentiment model")
model = pipeline.fit(train)
pred = model.transform(test)
acc = MulticlassClassificationEvaluator(metricName="accuracy").evaluate(pred)
f1 = MulticlassClassificationEvaluator(metricName="f1").evaluate(pred)
auc = BinaryClassificationEvaluator(metricName="areaUnderROC").evaluate(pred)
print(f"Test reviews: {test.count():,}")
print(f"Accuracy = {acc:.3f}   F1 = {f1:.3f}   AUC = {auc:.3f}")
save_table(spark.createDataFrame([(round(acc, 3), round(f1, 3), round(auc, 3))],
                                 ["accuracy", "f1", "auc"]), "task6e_sentiment_metrics")
print("\nConfusion matrix (rows = actual, columns = predicted):")
pred.groupBy("label").pivot("prediction", [0.0, 1.0]).count().orderBy("label").show()
print("Examples of model predictions:")
pred.select("review_text", "rating", "prediction").show(6, truncate=70)

banner("What do unhappy customers complain about?")
scored = model.transform(genuine).withColumn("text", F.lower("review_text"))
neg = scored.filter(F.col("prediction") == 0)
aspects = neg.agg(
    F.count("*").alias("negative_reviews"),
    F.round(100 * F.avg(F.col("text").rlike("deliver|late|damaged|rider|arrived").cast("int")), 1)
     .alias("mention_delivery_pct"),
    F.round(100 * F.avg(F.col("text").rlike("quality|fake|cheap|stopped working").cast("int")), 1)
     .alias("mention_quality_pct"),
    F.round(100 * F.avg(F.col("text").rlike("expensive|overpriced|money").cast("int")), 1)
     .alias("mention_price_pct"))
aspects.show()
save_table(aspects, "task6e_complaint_aspects")

banner("Products with the highest share of negative reviews (min. 50 reviews)")
products = load_products(spark)
worst = (scored.groupBy("product_id")
         .agg(F.count("*").alias("reviews"),
              F.round(100 * F.avg((F.col("prediction") == 0).cast("int")), 1).alias("negative_pct"),
              F.round(F.avg("rating"), 2).alias("avg_rating"))
         .filter("reviews >= 50")
         .join(products.select("product_id", "product_name", "category"), "product_id")
         .select("product_name", "category", "reviews", "negative_pct", "avg_rating")
         .orderBy(F.desc("negative_pct")))
worst.show(8, truncate=False)
save_table(worst, "task6e_products_negative_share")
spark.stop()
