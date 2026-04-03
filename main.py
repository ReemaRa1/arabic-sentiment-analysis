import pandas as pd
import random
import os
import kagglehub
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# =====================
# 1) تحميل البيانات
# =====================
path = kagglehub.dataset_download("mohamedelashry74/arabic-sentiment-twitter")

files = os.listdir(path)
csv_file = [f for f in files if f.endswith(".csv")][0]
file_path = os.path.join(path, csv_file)

# =====================
# 2) قراءة عينة فقط (مهم!)
# =====================
df = pd.read_csv(file_path, header=None) # Read without header
df = df.sample(10000)  # خفيفة وسريعة

# =====================
# 3) تجهيز البيانات
# =====================
df.columns = ["text", "sentiment"] # Assign column names
df = df.dropna()

X = df["text"]
y = df["sentiment"]

# =====================
# 4) تدريب النموذج
# =====================
vectorizer = TfidfVectorizer(max_features=3000)
X_vec = vectorizer.fit_transform(X)

model = MultinomialNB()
model.fit(X_vec, y)

# =====================
# 5) الردود
# =====================
responses = {
    -1: ["لا تحزن 🤍", "كل شيء بيعدي"], # Negative sentiment
    1: ["الحمدلله 🙌", "استمر 👏"],   # Positive sentiment
    0: ["خذ الأمور بهدوء 🌿"]           # Neutral sentiment
}

# =====================
# 6) تجربة المستخدم
# =====================
user_input = input("اكتب شعورك: ")

user_vec = vectorizer.transform([user_input])
prediction = model.predict(user_vec)[0]

print("\n🧠 الشعور:", prediction)

if prediction in responses:
    print("💬:", random.choice(responses[prediction]))
else:
    print("💬 ما عندي رد مناسب")
