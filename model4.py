import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from transformers import pipeline
import spacy
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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

# Define features and target
features = df[['commentsCount', 'sentiment', 'text_length']].copy()
target = df['likesCount']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=42
)

# **Important**: SVR is sensitive to the scale of the data. 
# We need to scale the features before training.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 7. ----- Model Training & Evaluation (SVR) -----
print("\n--- Running Support Vector Regressor ---")

# We use a copy of the dataframe to plot the time series
plot_df = df.copy()
plot_df.set_index('date', inplace=True)
plot_df['commentsCount'].resample('M').sum().plot()
plt.title('Monthly Comments Count Over Time')
plt.xlabel('Date')
plt.ylabel('Comments Count')
plt.show()

# Train the SVR model
model_svr = SVR(kernel='rbf', C=100, gamma=0.1) # RBF kernel is a good default for non-linear relationships
model_svr.fit(X_train_scaled, y_train)

# Make predictions on the scaled test data
y_pred_svr = model_svr.predict(X_test_scaled)
mae_svr = mean_absolute_error(y_test, y_pred_svr)
mse_svr = mean_squared_error(y_test, y_pred_svr)
r2_svr = r2_score(y_test, y_pred_svr)

print("Support Vector Regressor Metrics:")
print(f"MAE: {mae_svr:.3f}")
print(f"MSE: {mse_svr:.3f}")
print(f"R2 Score: {r2_svr:.3f}")

# Visualization of predictions vs true values for SVR
plt.scatter(y_test, y_pred_svr, alpha=0.5)
plt.title('Actual vs Predicted Likes Count (SVR)')
plt.xlabel('True Likes Count')
plt.ylabel('Predicted Likes Count')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.show()

# 8. ----- Future Projections (SVR) -----
future_features = X_test.copy()
future_features['commentsCount'] = future_features['commentsCount'] * 1.1
# Scale the future features before predicting
future_features_scaled = scaler.transform(future_features)
future_predictions_svr = model_svr.predict(future_features_scaled)
print("Future projections (simulated):")
print(future_predictions_svr[:5])

# 9. ----- Export Enhanced Dataset -----
df.to_csv(r'D:\SriSaketh\Climate Change Social Media Analytics\climate_nasa_enhanced.csv', index=False)