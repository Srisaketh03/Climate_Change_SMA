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

# 1. ----- Data Loading -----
df = pd.read_csv(r'D:\SriSaketh\Climate Change Social Media Analytics\climate_nasa.csv')

# ----- 2. Data Preprocessing -----
df['commentsCount'] = df['commentsCount'].fillna(0)
df['likesCount'] = df['likesCount'].fillna(0)
# Make sure there are no NaNs
df['text'] = df['text'].fillna('')
df['date'] = pd.to_datetime(df['date'])

# ----- 3. Exploratory Data Analysis (EDA) and Visualization -----
# Basic statistics and distributions
print(df.describe(include='all'))
sns.histplot(df['likesCount'], bins=30)
plt.title('Distribution of Likes Count')
plt.show()

# Temporal trend: number of comments over time
df.set_index('date', inplace=True)
df['commentsCount'].resample('M').sum().plot()
plt.title('Monthly Comments Count Over Time')
plt.xlabel('Date')
plt.ylabel('Comments Count')
plt.show()
df.reset_index(inplace=True)

# ----- 4. Feature Engineering -----
# Example: text length feature
df['text_length'] = df['text'].apply(len)

# Simplified example: assign numeric values to sentiment for model
sentiment_encoder = {"NEGATIVE": 0, "POSITIVE": 1, "NEUTRAL": 2}

# ----- 5. Sentiment Analysis with transformers -----
sentiment_model = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

df['sentiment_label'] = [
    sentiment_model(str(comment)[:512])[0]['label'] if comment else "NEUTRAL" 
    for comment in tqdm(df['text'])
]
# Encode sentiment as numeric for regression
df['sentiment'] = df['sentiment_label'].map(sentiment_encoder).fillna(2).astype(int)

# ----- 6. Topic Extraction using spaCy -----
nlp = spacy.load("en_core_web_sm")

def extract_topics(text):
    doc = nlp(text)
    return list(set(chunk.text for chunk in doc.noun_chunks))

df['topics'] = df['text'].apply(extract_topics)

# 7. ----- Model Training & Evaluation -----
# For demonstration, using likesCount as a proxy target variable to predict from features
features = df[['commentsCount', 'sentiment', 'text_length']].copy()
target = df['likesCount']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=42
)

# Train RandomForestRegressor
model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# Predict and Evaluate
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Model Evaluation Metrics:")
print(f"MAE: {mae:.3f}")
print(f"MSE: {mse:.3f}")
print(f"R2 Score: {r2:.3f}")

# Visualization of predictions vs true values
plt.scatter(y_test, y_pred,  alpha=0.5)
plt.title('Actual vs Predicted Likes Count (RandomForest Regressor)')
plt.xlabel('True Likes Count')
plt.ylabel('Predicted Likes Count')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.show()

# ----- 8. Future Projections SIMPLE EXAMPLE -----
# Creating mock future feature data as a demonstration
future_features = X_test.copy()
future_features['commentsCount'] = future_features['commentsCount'] * 1.1   # example increase
future_features['sentiment'] = future_features['sentiment']   # keep the same
future_features['text_length'] = future_features['text_length']

future_predictions = model.predict(future_features)
print("Future projections (simulated):")
print(future_predictions[:5])

# ----- 9. Export Enhanced Dataset -----
df.to_csv(r'D:\SriSaketh\Climate Change Social Media Analytics\climate_nasa_enhanced.csv', index=False)