import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from transformers import pipeline
import spacy
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb

# 1. ----- Data Loading -----
df = pd.read_csv(r'D:\SriSaketh\Climate Change Social Media Analytics\climate_nasa.csv')

# 2. ----- Data Preprocessing -----
df['commentsCount'] = df['commentsCount'].fillna(0)
df['likesCount'] = df['likesCount'].fillna(0)
df['text'] = df['text'].fillna('')
df['date'] = pd.to_datetime(df['date'])

# 3. ----- Exploratory Data Analysis (EDA) and Visualization -----
print(df.describe(include='all'))
sns.histplot(df['likesCount'], bins=30)
plt.title('Distribution of Likes Count')
plt.show()

# 4. ----- Feature Engineering -----
df['text_length'] = df['text'].apply(len)
sentiment_encoder = {"NEGATIVE": 0, "POSITIVE": 1, "NEUTRAL": 2}

# 5. ----- Sentiment Analysis with transformers -----
sentiment_model = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)
df['sentiment_label'] = [
    sentiment_model(str(comment)[:512])[0]['label'] if comment else "NEUTRAL"
    for comment in tqdm(df['text'])
]
df['sentiment'] = df['sentiment_label'].map(sentiment_encoder).fillna(2).astype(int)

# 6. ----- Topic Extraction using spaCy -----
nlp = spacy.load("en_core_web_sm")
def extract_topics(text):
    doc = nlp(text)
    return list(set(chunk.text for chunk in doc.noun_chunks))
df['topics'] = df['text'].apply(extract_topics)

# Define features and target for all models
features = df[['commentsCount', 'sentiment', 'text_length']].copy()
target = df['likesCount']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=42
)

# Function to run and evaluate a model
def run_model_pipeline(model, model_name, dataframe):
    print(f"\n--- Running {model_name} ---")

    # Time series plot
    # Use a copy of the DataFrame to avoid modifying the original
    plot_df = dataframe.copy()
    plot_df.set_index('date', inplace=True)
    plot_df['commentsCount'].resample('M').sum().plot()
    plt.title('Monthly Comments Count Over Time')
    plt.xlabel('Date')
    plt.ylabel('Comments Count')
    plt.show()

    # Train and evaluate the model
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"{model_name} Metrics:")
    print(f"MAE: {mae:.3f}")
    print(f"MSE: {mse:.3f}")
    print(f"R2 Score: {r2:.3f}")

    # Visualization of predictions vs true values
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.title(f'Actual vs Predicted Likes Count ({model_name})')
    plt.xlabel('True Likes Count')
    plt.ylabel('Predicted Likes Count')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.show()

    # Future projections
    future_features = X_test.copy()
    future_features['commentsCount'] = future_features['commentsCount'] * 1.1
    future_predictions = model.predict(future_features)
    print("Future projections (simulated):")
    print(future_predictions[:5])

    return model

# Run each model using the new function
model_rf = run_model_pipeline(RandomForestRegressor(random_state=42), "Random Forest Regressor", df)
model_xgb = run_model_pipeline(xgb.XGBRegressor(objective='reg:squarederror', random_state=42), "XGBoost Regressor", df)
model_lgb = run_model_pipeline(lgb.LGBMRegressor(objective='regression', random_state=42), "LightGBM Regressor", df)

# 9. ----- Export Enhanced Dataset -----
df.to_csv(r'D:\SriSaketh\Climate Change Social Media Analytics\climate_nasa_enhanced.csv', index=False)