import json, os, sys
import numpy as np
import pandas as pd 
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
import math

from pyspark.sql import SparkSession, Window, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import (Imputer, VectorAssembler, StandardScaler,
                                StringIndexer, OneHotEncoder)
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.functions import vector_to_array

spark = (SparkSession.builder
         .master("local[*]") #run on my local sysmtem / laptop
         .appName("smog") # App label given smog
         .config("spark.sql.session.timeZone", "Asia/Karachi") # convert time into pkr zone for any machine/system using it 
         #Making enough counter space for all process in driver memory( all space for spark to run)
         .config("spark.driver.memory", "4g") # deafult 1g caused app to crash so we changed it to 4g, so it has enough memory for running raw data, tables, model training
        
        #How many pieces data split into when grouping 
         #Too many bowls to serve Food that is way too less, covering alot of counter space
         .config("spark.sql.shuffle.partitions", "8") # default partitions 200 way to much, for small data, we changed to 8 based on Date like Jan 5 differnt 24h times in one partition
        
        
         .getOrCreate()) # create if not made, otherwise just get already made one

spark.sparkContext.setLogLevel("ERROR") #tells spark to print  ony real errors without fills up woith warn and info messages 
print("Spark started!") #this confirms spark is working and session wa screated 

CFG = json.load(open("project.json")) # loads the project.json file into CFG variable, which is a dictionary
DATA = CFG["dataset"]["file"] #takes data file path from that config file and stores it in DATA variable, path sint hard coded so changing dataset only menas editing the project json
print("reading:", DATA) #shows whihc file is being loaded 


#inferschema reads daat an extra time which is slower, instead fixed schema could be used 
raw = spark.read.csv(DATA, header=True, inferSchema=True) #loads 

#without the inferSchema, all columns would be strings, but we want numbers to be numbers, so we use inferSchema to let spark figure out the types of each column automatically
print("rows:", raw.count()) 
#SPARK IS LAZY AND only work when when action like this is called 

raw.show(3) # prints first three rows 

# ---------- Step 2: clean impossible values, keep real-data period ----------

raw.printSchema() #prints the schema of the dataframe, showing column names and types so we could know that inferschema guessed correctly or not

print("negative ozone before:", raw.filter(F.col("ozone") < 0).count()) #count the rows wheee ozone is negative, which is impossible, so we will clean it in the next step, sensor errors

pollutants = ["pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide",
              "sulphur_dioxide", "ozone", "dust", "aerosol_optical_depth"] #list of 8 pollutant columsn taht should never be neative

clean = raw
for c in pollutants:
    clean = clean.withColumn(c, F.when(F.col(c) < 0, None).otherwise(F.col(c))) # replaces negative values with None while keeping same values when not negative

print("negative ozone after:", clean.filter(F.col("ozone") < 0).count())

clean = clean.filter(F.col("timestamp") >= "2022-08-04")#Data before that is not reliable we take  from here 
print("rows after date filter:", clean.count())


# ---------- Step 3: hourly -> daily ----------

# 3a. the calendar date of each hour (Pakistan time)
clean = clean.withColumn("date", F.to_date("timestamp")) #from timsetamp it takes the date only to group the days

# 3b. wind as arrows (u = east-west part, v = north-south part)
rad = F.radians(F.col("wind_direction_10m"))
clean = (clean
         .withColumn("wind_u", -F.col("wind_speed_10m") * F.sin(rad)) #wond blow east- west 
         .withColumn("wind_v", -F.col("wind_speed_10m") * F.cos(rad))) #wind blow north-south

# 3c. one row per city per day
           #pollutants  + weather 

mean_cols = pollutants + ["temperature_2m", "relative_humidity_2m", "dew_point_2m",
                          "wind_speed_10m", "surface_pressure", "cloud_cover",
                          "wind_u", "wind_v"]


daily = (clean.groupBy("city", "date") #groupby city and date  example lahore 17th Jan all hors of thsi day of lahore city 
         .agg(*[F.mean(c).alias(c) for c in mean_cols], #using agagregate ftn  for loop working here to take mean of all columns in mean_cols list and rename them with same name
              
              # raIN IMPORTATNT AS IT wash off smog right so w eneed to cslcultw its value for each day, so we take sum of precipitation for each day to get total rainfall in a day while temp is inn degree celcius and wind speed is in m/s, so we take mean of them for each day
              F.sum("precipitation").alias("precipitation"), #while ins ame loop we take sum of precipitation because it is total rainfall in a day
              F.count("pm2_5").alias("pm25_hours"),
               #pm25_hours is the number of hours in a day that have valid pm2.5 readings, which is important for EPA rules  18 rule
              F.mean(F.when(F.hour("timestamp") >= 18, F.col("pm2_5"))).alias("pm25_evening_mean")))## take sonly 6pm to 12pm hours for each day to get evening pm2.5 mean, sinc enight build s show tomorrow high smog, so we take evening pm2.5 mean to predict next day smog


# 3d. turn the average arrow back into a direction in degrees
daily = daily.withColumn("wind_direction_10m",
    (F.degrees(F.atan2(-F.col("wind_u"), -F.col("wind_v"))) + 360) % 360)

# 3e. EPA rule: a day counts only with >= 18 hourly PM2.5 values
print("city-days before 18-hour rule:", daily.count()) 
daily = daily.filter(F.col("pm25_hours") >= 18) # count days with at leats 18 hrs or greater since US EPA rules 75% completness rule ,10hrs cant give reliable avg 2.5
print("city-days after 18-hour rule:", daily.count()) #rows after conditon 

daily.orderBy("city", "date").show(3) 


# ---------- Step 4a: target + PM2.5 history ----------
w = Window.partitionBy("city").orderBy("date")

daily = (daily
    .withColumn("next_date", F.lead("date").over(w))
    .withColumn("next_pm",   F.lead("pm2_5").over(w))
    .withColumn("smog_next_day",
        F.when(F.datediff("next_date", "date") == 1,
               (F.col("next_pm") >= 55.5).cast("int")))
    .withColumn("pm25_lag1",  F.lag("pm2_5", 1).over(w))
    .withColumn("pm25_roll3", F.avg("pm2_5").over(w.rowsBetween(-2, 0)))
    .withColumn("pm25_roll7", F.avg("pm2_5").over(w.rowsBetween(-6, 0))))

daily.select("city", "date", "pm2_5", "pm25_lag1", "pm25_roll3",
             "next_pm", "smog_next_day").orderBy("city", "date").show(6)
print("rows without a target:", daily.filter(F.col("smog_next_day").isNull()).count())
daily.groupBy("smog_next_day").count().show()

# ---------- Step 4b: season, rain flag, skewness check ----------
TRAIN_END = "2025-10-30"

daily = (daily
    .withColumn("doy_sin", F.sin(2 * math.pi * F.dayofyear("date") / 365.25))
    .withColumn("doy_cos", F.cos(2 * math.pi * F.dayofyear("date") / 365.25))
    .withColumn("rain_flag", (F.col("precipitation") >= 1.0).cast("int")))

skew_cols = pollutants + ["pm25_lag1", "pm25_roll3", "pm25_roll7",
                          "precipitation", "wind_speed_10m"]
train_days = daily.filter(F.col("date") <= TRAIN_END)
skews = train_days.select([F.skewness(c).alias(c) for c in skew_cols]).first().asDict()
for c, s in skews.items():
    print(f"{c:25s} skew = {s:6.2f}")

# ---------- Step 4c: log1p for skewed columns ----------
log_cols = [c for c, s in skews.items() if s > 1]
print("log1p applied to:", log_cols)

for c in log_cols:
    daily = daily.withColumn("log_" + c, F.log1p(F.col(c)))

# IMPROVEMENT: log-transform the evening mean (same treatment as other PM2.5 levels)
daily = daily.withColumn("log_pm25_evening_mean", F.log1p(F.col("pm25_evening_mean")))    

daily = daily.cache()   # keep the finished daily table in memory

check = daily.filter(F.col("date") <= TRAIN_END) \
             .select(F.skewness("log_pm2_5"), F.skewness("log_dust"),
                     F.skewness("log_precipitation")).first()
print("skew after log1p (pm2_5, dust, precipitation):", [round(v, 2) for v in check])



# ---------- Step 5: chronological split + id files ----------
TEST_START = "2025-11-01"

model_df = daily.filter(F.col("smog_next_day").isNotNull())
train = model_df.filter(F.col("date") <= TRAIN_END)
test  = model_df.filter(F.col("date") >= TEST_START)

n_tr, n_te = train.count(), test.count()
print("train city-days:", n_tr, "| test city-days:", n_te,
      "| test share:", round(n_te / (n_tr + n_te), 3))
print("smog share train:", round(train.agg(F.mean("smog_next_day")).first()[0], 3),
      "| test:", round(test.agg(F.mean("smog_next_day")).first()[0], 3))

os.makedirs("results", exist_ok=True)
for name, part in [("train", train), ("test", test)]:
    ids = (clean.join(part.select("city", "date"), on=["city", "date"])
                .select("city_timestamp").orderBy("city_timestamp"))
    pdf = ids.toPandas()
    pdf.to_csv(f"results/{name}_ids.csv", index=False)
    print(name, "hourly ids written:", len(pdf))

# ---------- Step 6: preprocessing Pipeline (fitted on train only) ----------
num_cols = ["log_" + c for c in log_cols] + [
    "ozone", "temperature_2m", "relative_humidity_2m", "dew_point_2m",
    "wind_u", "wind_v", "surface_pressure", "cloud_cover",
    "rain_flag", "doy_sin", "doy_cos", "log_pm25_evening_mean"]
print("numeric features:", len(num_cols))

keep = ["city", "date", "pm2_5", "smog_next_day"] + \
       [F.col(c).cast("double").alias(c) for c in num_cols]
train = train.select(*keep)
test  = test.select(*keep)

nulls = train.select([F.sum(F.col(c).isNull().cast("int")).alias(c)
                      for c in num_cols]).first().asDict()
print("missing values in train:", {c: n for c, n in nulls.items() if n > 0})

imp_cols = [c + "_imp" for c in num_cols]
prep = Pipeline(stages=[
    Imputer(inputCols=num_cols, outputCols=imp_cols, strategy="median"),
    VectorAssembler(inputCols=imp_cols, outputCol="num_vec"),
    StandardScaler(inputCol="num_vec", outputCol="num_scaled",
                   withMean=True, withStd=True),
    StringIndexer(inputCol="city", outputCol="city_idx",
                  stringOrderType="alphabetAsc"),
    OneHotEncoder(inputCols=["city_idx"], outputCols=["city_ohe"]),
    VectorAssembler(inputCols=["num_scaled", "city_ohe"], outputCol="features"),
])

prep_model = prep.fit(train)
train_p = prep_model.transform(train)
test_p  = prep_model.transform(test)

print("features per row:", train_p.select("features").first()[0].size)

with open("results/spark_plan.txt", "w") as f:
    f.write(test_p._jdf.queryExecution().toString())
print("plan has 'Physical Plan':", "Physical Plan" in open("results/spark_plan.txt").read())



# ---------- Step 7: class weights, LR and RF ----------
n  = train_p.count()
n1 = train_p.filter(F.col("smog_next_day") == 1).count()
w1, w0 = n / (2 * n1), n / (2 * (n - n1))
print(f"class weights: smog = {w1:.3f}, clean = {w0:.3f}")

train_p = train_p.withColumn("w", F.when(F.col("smog_next_day") == 1, w1).otherwise(w0)).cache()
test_p  = test_p.cache()
print("cached train rows:", train_p.count(), "| test rows:", test_p.count())

lr = LogisticRegression(featuresCol="features", labelCol="smog_next_day",
                        weightCol="w", regParam=0.01, elasticNetParam=0.5, maxIter=100)
rf = RandomForestClassifier(featuresCol="features", labelCol="smog_next_day",
                            weightCol="w", numTrees=200, maxDepth=10,
                            featureSubsetStrategy="sqrt", seed=808)
lr_model = lr.fit(train_p)
rf_model = rf.fit(train_p)

def add_p1(model, df):
    return model.transform(df).withColumn("p1", vector_to_array("probability")[1])

def bal_acc(df, cutoff=0.5):
    d = df.withColumn("pred", (F.col("p1") >= cutoff).cast("int"))
    rows = d.groupBy("smog_next_day").agg(
        F.mean((F.col("pred") == F.col("smog_next_day")).cast("int")).alias("rec")).collect()
    return sum(r["rec"] for r in rows) / len(rows)

print("TRAIN balanced accuracy  LR:", round(bal_acc(add_p1(lr_model, train_p)), 3),
      "| RF:", round(bal_acc(add_p1(rf_model, train_p)), 3))

cities = prep_model.stages[3].labels
feat_names = num_cols + ["city_" + c for c in cities[:-1]]
imp = sorted(zip(feat_names, rf_model.featureImportances.toArray()), key=lambda t: -t[1])
print("RF top 8 features:")
for name, v in imp[:8]:
    print(f"   {name:25s} {v:.3f}")

    # ---------- Step 8a: choose the probability cut-off on a validation year ----------
INNER_END = "2024-10-30"
VAL_START = "2024-11-01"

inner = train.filter(F.col("date") <= INNER_END)
val   = train.filter(F.col("date") >= VAL_START)

inner_prep = prep.fit(inner)                 # medians, means, SDs from inner rows only
inner_p = inner_prep.transform(inner)
val_p   = inner_prep.transform(val).cache()

m  = inner_p.count()
m1 = inner_p.filter(F.col("smog_next_day") == 1).count()
iw1, iw0 = m / (2 * m1), m / (2 * (m - m1))
inner_p = inner_p.withColumn("w", F.when(F.col("smog_next_day") == 1, iw1).otherwise(iw0)).cache()
print("inner train rows:", inner_p.count(), "| validation rows:", val_p.count())

def ba_np(y, p, cut):
    pred = (p >= cut).astype(int)
    return 0.5 * ((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean())

cutoffs = np.round(np.arange(0.05, 0.96, 0.01), 2)
best_cut = {}
for name, est in [("LR", lr), ("RF", rf)]:
    mdl = est.fit(inner_p)
    v = add_p1(mdl, val_p).select("smog_next_day", "p1").toPandas()
    y, p = v["smog_next_day"].values, v["p1"].values
    scores = [ba_np(y, p, c) for c in cutoffs]
    i = int(np.argmax(scores))
    best_cut[name] = float(cutoffs[i])
    print(f"{name}: best cut-off {cutoffs[i]:.2f} -> validation BA {scores[i]:.3f}"
          f"   (at 0.50: {ba_np(y, p, 0.5):.3f})")

pv = val.select("smog_next_day",
                (F.col("pm2_5") >= 55.5).cast("int").alias("p")).toPandas()
print("persistence on validation:",
      round(ba_np(pv["smog_next_day"].values, pv["p"].values, 0.5), 3))

# ---------- Step 8b: predictions on the TEST year ----------
te = (add_p1(lr_model, test_p).select("city", "date", "pm2_5", "smog_next_day",
                                      F.col("p1").alias("p_lr"))
      .join(add_p1(rf_model, test_p).select("city", "date", F.col("p1").alias("p_rf")),
            on=["city", "date"])
      .orderBy("city", "date")
      .toPandas())
y = te["smog_next_day"].values
print("test rows collected:", len(te))

share = train.agg(F.mean("smog_next_day")).first()[0]
rng = np.random.default_rng(808)

preds = {
    "stratified_random":   (rng.random(len(y)) < share).astype(int),
    "persistence":         (te["pm2_5"].values >= 55.5).astype(int),
    "logistic_regression": (te["p_lr"].values >= best_cut["LR"]).astype(int),
    "random_forest":       (te["p_rf"].values >= best_cut["RF"]).astype(int),
}

for name, pr in preds.items():
    print(f"{name:20s} BA {ba_np(y, pr, 0.5):.3f} | smog caught {(pr[y == 1] == 1).mean():.3f}"
          f" | clean correct {(pr[y == 0] == 0).mean():.3f}")

    # ---------- Step 8c: bootstrap intervals + metrics.csv ----------
PRIMARY = CFG["primary_metric"]
B = 1000
rng_b = np.random.default_rng(808)
idx = rng_b.integers(0, len(y), size=(B, len(y)))

boot = {name: np.array([ba_np(y[i], pr[i], 0.5) for i in idx])
        for name, pr in preds.items()}

info = {"stratified_random":   ("baseline",      "numpy"),
        "persistence":         ("persistence",   "numpy"),
        "logistic_regression": ("linear",        "spark"),
        "random_forest":       ("tree_ensemble", "spark")}

rows = []
for name, pr in preds.items():
    value = ba_np(y, pr, 0.5)
    lo, hi = np.percentile(boot[name], [2.5, 97.5])
    fam, eng = info[name]
    rows.append({"model": name, "family": fam, "engine": eng, "metric": PRIMARY,
                 "value": round(value, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)})

metrics = pd.DataFrame(rows)
metrics.to_csv("results/metrics.csv", index=False)
print(metrics.to_string(index=False))

print("\nPaired comparison with persistence (same resamples):")
for name in ["logistic_regression", "random_forest"]:
    d = boot[name] - boot["persistence"]
    lo, hi = np.percentile(d, [2.5, 97.5])
    diff = ba_np(y, preds[name], 0.5) - ba_np(y, preds["persistence"], 0.5)
    print(f"   {name:20s} - persistence = {diff:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]"
          f"  | model better in {(d > 0).mean():.1%} of resamples")
    
   
# ---------- Step 9: Tableau files ----------
from src.make_tableau_data import export_tableau

next_pm = daily.select("city", "date", "next_pm").toPandas()
te_tab = te.merge(next_pm, on=["city", "date"], how="left")

coords = (raw.groupBy("city")
             .agg(F.first("latitude").alias("latitude"), F.first("longitude").alias("longitude"))
             .toPandas())

daily_pdf = daily.select("city", "date", "pm2_5", "dust", "wind_speed_10m",
                         "temperature_2m").toPandas()

export_tableau(te_tab, preds, metrics, boot, best_cut, daily_pdf, coords, imp)
