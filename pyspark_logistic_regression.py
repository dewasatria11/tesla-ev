from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StringIndexer, StandardScaler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.sql.functions import col
import os

def main():
    # --- AUTO-CONFIGURATION JAVA HOME ---
    # Memaksa menggunakan Java 17 jika terdeteksi, untuk menghindari error di Java 25
    java_17_path = "/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"
    if os.path.exists(java_17_path):
        print(f"✅ Detected Java 17 at: {java_17_path}")
        print("   Setting JAVA_HOME to use Java 17...")
        os.environ["JAVA_HOME"] = java_17_path
        os.environ["PATH"] = f"{java_17_path}/bin:{os.environ.get('PATH', '')}"
    else:
        print("⚠️ Java 17 path not found. Using system default Java.")
    # ------------------------------------

    # 1. Initialize Spark Session
    # Menggunakan local[*] untuk menggunakan semua core CPU yang tersedia
    # Menambahkan konfigurasi untuk Java 17+ (termasuk Java 23) untuk menghindari error 'getSubject'
    spark = SparkSession.builder \
        .appName("Tesla_EV_Logistic_Regression_Classification") \
        .config("spark.driver.extraJavaOptions", "--add-opens=java.base/javax.security.auth=ALL-UNNAMED --add-opens=java.base/java.lang=ALL-UNNAMED --add-opens=java.base/java.util=ALL-UNNAMED --add-opens=java.base/java.io=ALL-UNNAMED --add-opens=java.base/java.nio=ALL-UNNAMED --add-opens=java.base/sun.nio.ch=ALL-UNNAMED") \
        .config("spark.executor.extraJavaOptions", "--add-opens=java.base/javax.security.auth=ALL-UNNAMED --add-opens=java.base/java.lang=ALL-UNNAMED --add-opens=java.base/java.util=ALL-UNNAMED --add-opens=java.base/java.io=ALL-UNNAMED --add-opens=java.base/java.nio=ALL-UNNAMED --add-opens=java.base/sun.nio.ch=ALL-UNNAMED") \
        .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    print("✅ Wiper Spark Session Created")

    # 2. Load Data
    # Memuat dataset hasil integrasi
    data_path = "dataset_new.csv"
    try:
        df = spark.read.csv(data_path, header=True, inferSchema=True)
        print(f"✅ Data loaded successfully from {data_path}")
        print(f"   Total Records: {df.count()}")
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return

    print("\n--- Data Preview ---")
    df.show(5)

    # 3. Data Preprocessing for Classification
    # Tujuan: Memprediksi 'model' (kategori) berdasarkan spesifikasi teknisnya.
    # Target Variable: 'model' (Model 3, Model S, Model X)
    # Features: Battery, Range, Price, Top Speed, Efficiency

    # a. Convert String Label 'model' to Numerical Index
    # Logistic Regression di Spark membutuhkan numerical label
    label_indexer = StringIndexer(inputCol="model", outputCol="label")
    df_indexed = label_indexer.fit(df).transform(df)

    print("\n--- Label Indexing Mapping ---")
    # Menampilkan mapping dari label string ke index
    label_indexer.fit(df).labels
    for i, label in enumerate(label_indexer.fit(df).labels):
        print(f"   Class {i}: {label}")

    # b. Feature Selection & Vector Assembly
    # Memilih kolom fitur numerik yang relevan
    feature_cols = [
        "avg_ev_battery_kwh", 
        "avg_ev_range_km", 
        "avg_ev_price_usd", 
        "avg_top_speed_kmph", 
        "avg_efficiency_score"
    ]
    
    # Memastikan kolom fitur berupa angka (cast to double jika perlu)
    for col_name in feature_cols:
        df_indexed = df_indexed.withColumn(col_name, col(col_name).cast("double"))

    # Menggabungkan fitur menjadi satu kolom vektor 'features'
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_raw")
    df_vector = assembler.transform(df_indexed)

    # c. Feature Scaling (Standardization)
    # Penting untuk Logistic Regression (distance-based / gradient descent optimization)
    scaler = StandardScaler(inputCol="features_raw", outputCol="features", withStd=True, withMean=True)
    scaler_model = scaler.fit(df_vector)
    df_final = scaler_model.transform(df_vector)

    # 4. Split Data (Train/Test)
    # Karena dataset kecil (aggregated), kita gunakan porsi training besar
    train_data, test_data = df_final.randomSplit([0.7, 0.3], seed=42)
    
    print(f"\n✅ Data Split Completed")
    print(f"   Training Set: {train_data.count()} records")
    print(f"   Test Set: {test_data.count()} records")

    # 5. Build Logistic Regression Model
    # Menggunakan multinomial family karena target memiliki > 2 kelas (Model S, 3, X)
    lr = LogisticRegression(featuresCol="features", labelCol="label", family="multinomial", maxIter=100)
    
    print("\nTraining Logistic Regression Model...")
    lr_model = lr.fit(train_data)
    print("✅ Model Trained")

    # ... (previous code) ...

    # 6. Evaluation & Saving Results
    output_file = "logistic_regression_result.txt"
    
    print(f"\nWriting results to {output_file}...")
    
    with open(output_file, "w") as f:
        f.write("=== Tesla EV Logistic Regression Model Results ===\n\n")
        
        # Predictions
        predictions = lr_model.transform(test_data)
        f.write("--- Sample Predictions (Top 20) ---\n")
        # Convert to pandas for clean string representation in file
        pred_sample = predictions.select("model", "label", "prediction", "probability").limit(20).toPandas()
        f.write(pred_sample.to_string(index=False))
        f.write("\n\n")

        # Accuracy
        evaluator = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
        accuracy = evaluator.evaluate(predictions)
        f.write(f"🎯 Model Accuracy: {accuracy:.2%}\n\n")
        print(f"🎯 Model Accuracy: {accuracy:.2%}")

        # Coefficients
        f.write("--- Model Coefficients ---\n")
        f.write(f"Features: {feature_cols}\n")
        f.write("Coefficient Matrix:\n")
        f.write(str(lr_model.coefficientMatrix))
        f.write("\n")

    print(f"✅ Results successfully saved to {output_file}")

    spark.stop()

if __name__ == "__main__":
    main()
